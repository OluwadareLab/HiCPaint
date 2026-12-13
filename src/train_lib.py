from __future__ import annotations

import argparse
import contextlib
import math
import os
import shutil
import time
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

import torch
import torch.distributed as dist
import torch.nn as nn
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader, DistributedSampler
from tqdm import tqdm

from src.configs import DEFAULT_CONFIG_PATH, config_to_train_defaults, load_config
from src.data_loader.load_data import (
    MASK_PLACEMENTS,
    CustomDataset,
    ImageDataset,
    dataloader_worker_init,
)
from src.loss import (
    AdversarialLoss,
    distance_weighted_loss,
    extract_hole_bboxes,
    feature_matching_loss,
    gradient_loss,
    insulation_loss,
    masked_charbonnier_loss,
    masked_l1_loss,
    masked_mse_loss,
    masked_ssim_loss,
    r1_penalty,
    spectral_loss,
    stratum_corr_loss,
)
from src.metric import ValImageMetrics, balanced_pick, masked_selection_score
from src.model import DiffusionTransformer, PatchDiscriminator
from src.utils import (
    DiffusionSchedule,
    ModelEma,
    append_csv_row,
    barrier,
    build_warmup_cosine_scheduler,
    cleanup_distributed,
    init_distributed,
    is_main_process,
    plot_train_val_errors,
    select_fixed_indices,
    unwrap_model,
    visualize_gt_masked_pred,
    write_log,
)


def _resolve_split_records(
    record_prefix: Optional[str],
    train_records: Optional[str],
    val_records: Optional[str],
    test_records: Optional[str],
) -> Dict[str, str]:
    """Map each split to its exclusive record file (no internal train split)."""
    explicit = {
        "train": train_records,
        "val": val_records,
        "test": test_records,
    }
    resolved: Dict[str, str] = {}
    for split, path in explicit.items():
        if path:
            resolved[split] = str(path)
        elif record_prefix:
            resolved[split] = f"{record_prefix}.{split}"
        else:
            raise ValueError(
                f"Missing {split} records: set file.{split}_records in config "
                "or pass --train-records/--val-records/--test-records "
                "(or --record-prefix)."
            )
    return resolved


def build_dataloaders(
    img_dir: str,
    batch_size: int,
    image_size: int = 256,
    mask_size: int = 64,
    mask_placement: str = "mixed",
    num_workers: int = 4,
    seed: int = 42,
    subset_fraction: float = 1.0,
    test_max_zero_frac: float = 0.5,
    distributed: bool = False,
    rank: int = 0,
    world_size: int = 1,
    record_prefix: Optional[str] = None,
    train_records: Optional[str] = None,
    val_records: Optional[str] = None,
    test_records: Optional[str] = None,
    log_path: Optional[str] = None,
) -> Tuple[Dict[str, DataLoader], Dict[str, Optional[DistributedSampler]]]:
    """Build loaders from exclusive .train/.val/.test files (no internal split)."""
    test_zf = float(test_max_zero_frac)
    if not (0.0 <= test_zf <= 1.0):
        raise ValueError(f"test_max_zero_frac must be in [0, 1], got {test_zf}")
    split_files = _resolve_split_records(
        record_prefix=record_prefix,
        train_records=train_records,
        val_records=val_records,
        test_records=test_records,
    )
    loaders: Dict[str, DataLoader] = {}
    samplers: Dict[str, Optional[DistributedSampler]] = {}
    for split, shuffle, deterministic in (
        ("train", True, False),
        ("val", False, True),
        ("test", False, True),
    ):
        record_file = split_files[split]
        if not os.path.isfile(record_file):
            raise FileNotFoundError(f"Missing record file: {record_file}")
        # Different seed offset per split so subsets don't share the same indices.
        split_seed = int(seed) + {"train": 0, "val": 1, "test": 2}[split]
        max_zero_frac = test_zf if split == "test" else 0.5
        split_t0 = time.perf_counter()
        dataset: ImageDataset = CustomDataset(
            record_file=record_file,
            img_dir=img_dir,
        ).get_dataset(
            mask_size=mask_size,
            mask_placement=mask_placement,
            seed=split_seed,
            deterministic_masks=deterministic,
            image_size=image_size,
            subset_fraction=subset_fraction,
            max_zero_frac=max_zero_frac,
            verbose=False,
        )
        sampler: Optional[DistributedSampler] = None
        if distributed and split == "train":
            sampler = DistributedSampler(
                dataset,
                num_replicas=world_size,
                rank=rank,
                shuffle=True,
                seed=seed,
            )
        loader_kwargs = {
            "batch_size": batch_size,
            "shuffle": shuffle and sampler is None and len(dataset) > 0,
            "sampler": sampler,
            "num_workers": num_workers,
            "pin_memory": True,
            "drop_last": split == "train",
        }
        if num_workers > 0:
            loader_kwargs["persistent_workers"] = True
            loader_kwargs["prefetch_factor"] = 4
            loader_kwargs["worker_init_fn"] = dataloader_worker_init
        loaders[split] = DataLoader(dataset, **loader_kwargs)
        samplers[split] = sampler
        if is_main_process(rank):
            elapsed = time.perf_counter() - split_t0
            n_samples = len(dataset)
            n_batches = len(loaders[split])
            write_log(
                f"  {split:<5} | {n_samples:>7,} samples ({n_batches:>5,} batches) | "
                f"{_format_duration(elapsed):>6} | {record_file}",
                log_path,
            )
    return loaders, samplers


def _prepare_batch(
    batch: Dict[str, torch.Tensor],
    device: torch.device,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    gt = batch["gt"].to(device, non_blocking=True)
    mask = batch["mask"].to(device, non_blocking=True)
    masked = batch["masked"].to(device, non_blocking=True)
    structure = torch.cat(
        [
            batch["edge"].to(device, non_blocking=True),
            batch["line"].to(device, non_blocking=True),
            batch["dot"].to(device, non_blocking=True),
        ],
        dim=1,
    )
    return gt, mask, masked, structure


def _model_input(
    x_t: torch.Tensor, mask: torch.Tensor, masked: torch.Tensor
) -> torch.Tensor:
    """Blind DiT input: noisy hole map + mask + known pixels (no clean gt)."""
    return torch.cat([x_t, mask, masked], dim=1)


def _pred_channels(model_out: torch.Tensor, gt_channels: int = 1) -> torch.Tensor:
    return model_out[:, :gt_channels]


def _compose(
    mask: torch.Tensor, masked: torch.Tensor, x0: torch.Tensor
) -> torch.Tensor:
    return ((1.0 - mask) * masked + mask * x0).clamp(0.0, 1.0)


def _disc_input(
    image: torch.Tensor,
    mask: torch.Tensor,
    masked: torch.Tensor,
) -> torch.Tensor:
    """Conditional PatchGAN input: judge the map against its mask and known context."""
    return torch.cat([image, mask, masked], dim=1)


def _amp_dtype(use_amp: bool, device: torch.device) -> Optional[torch.dtype]:
    """bf16 when the device supports it; ``None`` disables autocast (fp32)."""
    if not use_amp or device.type != "cuda":
        return None
    if not torch.cuda.is_bf16_supported():
        return None
    return torch.bfloat16


def _autocast(device: torch.device, dtype: Optional[torch.dtype]):
    if dtype is None:
        return contextlib.nullcontext()
    return torch.autocast(device_type=device.type, dtype=dtype)


def param_groups(model: nn.Module, weight_decay: float) -> List[Dict[str, Any]]:
    """Decay matmul/conv weights only; norms, biases and gains stay undecayed."""
    decay: List[nn.Parameter] = []
    no_decay: List[nn.Parameter] = []
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if p.ndim <= 1 or name.endswith(".bias"):
            no_decay.append(p)
        else:
            decay.append(p)
    return [
        {"params": decay, "weight_decay": float(weight_decay)},
        {"params": no_decay, "weight_decay": 0.0},
    ]


@dataclass
class LossConfig:
    """Loss weights and ``t``-gating fractions for one training step."""

    charbonnier_weight: float = 1.0
    charbonnier_eps: float = 1.0e-3
    x0_l1_weight: float = 0.0
    x0_l1_t_max_frac: float = 0.3
    ssim_weight: float = 0.1
    ssim_t_max_frac: float = 1.0
    strat_weight: float = 0.5
    insulation_weight: float = 0.25
    insulation_window: int = 8
    grad_weight: float = 0.05
    dist_weight: float = 0.0
    spectral_weight: float = 0.0
    struct_t_max_frac: float = 1.0
    adv_weight: float = 0.05
    adv_t_max_frac: float = 1.0
    adaptive_adv: bool = False
    adv_lambda_max: float = 1.0e4
    fm_weight: float = 0.0
    min_snr_gamma: float = 0.0
    high_t_bias: float = 0.0
    zero_hole_prob: float = 0.0
    d_r1_gamma: float = 10.0
    d_r1_every: int = 16


def _enabled_error_specs(loss_cfg: LossConfig) -> List[Tuple[str, str]]:
    """Ordered ``(key, title)`` pairs for all enabled train/val error metrics."""
    specs: List[Tuple[str, str]] = [("mse", "Masked MSE")]
    if loss_cfg.charbonnier_weight > 0:
        specs.append(("base", "Charbonnier Loss"))
    if loss_cfg.x0_l1_weight > 0:
        specs.append(("x0_l1", "x0 L1 Loss"))
    if loss_cfg.ssim_weight > 0:
        specs.append(("ssim", "Masked SSIM Loss"))
    if loss_cfg.strat_weight > 0:
        specs.append(("strat", "Stratum Corr Loss"))
    if loss_cfg.insulation_weight > 0:
        specs.append(("insul", "Insulation Loss"))
    if loss_cfg.grad_weight > 0:
        specs.append(("grad", "Gradient Loss"))
    if loss_cfg.dist_weight > 0:
        specs.append(("dist", "Distance Loss"))
    if loss_cfg.spectral_weight > 0:
        specs.append(("spec", "Spectral Loss"))
    specs.append(("rec", "Total Rec Loss"))
    return specs


def _compute_rec_losses(
    base_pred: torch.Tensor,
    base_target: torch.Tensor,
    pred: torch.Tensor,
    gt: torch.Tensor,
    mask: torch.Tensor,
    t: torch.Tensor,
    schedule: DiffusionSchedule,
    prediction: str,
    cfg: LossConfig,
    hole_bboxes: Any,
    use_ssim: bool,
    use_struct: bool,
) -> Dict[str, torch.Tensor]:
    """Compute base + enabled SSIM/structure reconstruction losses."""
    use_ssim_active = bool(use_ssim) and cfg.ssim_weight > 0
    use_struct_active = bool(use_struct)
    use_x0_l1 = cfg.x0_l1_weight > 0
    n_t = schedule.num_timesteps
    snr_w = schedule.min_snr_weights(t, cfg.min_snr_gamma, prediction)
    ssim_w = (t <= int(cfg.ssim_t_max_frac * n_t)).float() if use_ssim_active else None
    struct_w = (
        (t <= int(cfg.struct_t_max_frac * n_t)).float() if use_struct_active else None
    )
    x0_l1_w = (t <= int(cfg.x0_l1_t_max_frac * n_t)).float() if use_x0_l1 else None

    loss_mse = masked_mse_loss(base_pred, base_target, mask)
    loss_base = masked_charbonnier_loss(
        base_pred,
        base_target,
        mask,
        eps=cfg.charbonnier_eps,
        sample_weight=snr_w,
    )
    zero = pred.new_zeros(())
    loss_x0_l1 = (
        masked_l1_loss(pred, gt, mask, sample_weight=x0_l1_w) if use_x0_l1 else zero
    )
    loss_ssim = (
        masked_ssim_loss(
            pred, gt, mask, sample_weight=ssim_w, hole_bboxes=hole_bboxes
        )
        if use_ssim_active
        else zero
    )
    loss_strat = zero
    loss_insul = zero
    loss_grad = zero
    loss_dist = zero
    loss_spec = zero
    if use_struct_active:
        if cfg.strat_weight > 0:
            loss_strat = stratum_corr_loss(
                pred, gt, mask, sample_weight=struct_w, hole_bboxes=hole_bboxes
            )
        if cfg.insulation_weight > 0:
            loss_insul = insulation_loss(
                pred,
                gt,
                mask,
                window=cfg.insulation_window,
                sample_weight=struct_w,
                hole_bboxes=hole_bboxes,
            )
        if cfg.grad_weight > 0:
            loss_grad = gradient_loss(pred, gt, mask, sample_weight=struct_w)
        if cfg.dist_weight > 0:
            loss_dist = distance_weighted_loss(
                pred, gt, mask, sample_weight=struct_w
            )
        if cfg.spectral_weight > 0:
            loss_spec = spectral_loss(pred, gt, mask, sample_weight=struct_w)

    loss_rec = (
        cfg.charbonnier_weight * loss_base
        + cfg.x0_l1_weight * loss_x0_l1
        + cfg.ssim_weight * loss_ssim
        + cfg.strat_weight * loss_strat
        + cfg.insulation_weight * loss_insul
        + cfg.grad_weight * loss_grad
        + cfg.dist_weight * loss_dist
        + cfg.spectral_weight * loss_spec
    )
    return {
        "mse": loss_mse,
        "base": loss_base,
        "x0_l1": loss_x0_l1,
        "ssim": loss_ssim,
        "strat": loss_strat,
        "insul": loss_insul,
        "grad": loss_grad,
        "dist": loss_dist,
        "spec": loss_spec,
        "rec": loss_rec,
    }


@torch.no_grad()
def evaluate(
    model: nn.Module,
    loader: DataLoader,
    schedule: DiffusionSchedule,
    device: torch.device,
    image_metrics: Optional[ValImageMetrics] = None,
    prediction: str = "x0",
    infer_t: int = -1,
    loss_cfg: Optional[LossConfig] = None,
    use_ssim: bool = False,
    use_struct: bool = False,
) -> Dict[str, float]:
    """Val/test: train-matched hole loss + one-step image metrics."""
    model.eval()
    raw = unwrap_model(model)
    if image_metrics is not None:
        image_metrics.reset()

    total = 0.0
    total_infer = 0.0
    count = 0
    rec_sums: Dict[str, float] = {}
    for batch in tqdm(loader, desc="Eval", leave=False):
        hole_bboxes = (
            extract_hole_bboxes(batch["mask"]) if loss_cfg is not None else None
        )
        gt, mask, masked, structure = _prepare_batch(batch, device)
        b = gt.shape[0]
        # Deterministic low-discrepancy t (golden-ratio stride) for epoch-comparable val_loss.
        n_t = schedule.num_timesteps
        stride = max(1, round(0.6180339887 * n_t))
        while math.gcd(stride, n_t) != 1:
            stride += 1
        t = ((torch.arange(b, device=device) + count) * stride) % n_t
        x_t, noise = schedule.blind_q_sample(gt, mask, masked, t)
        y = torch.zeros(b, dtype=torch.long, device=device)
        out = raw(_model_input(x_t, mask, masked), t, y, structure=structure)
        if prediction == "x0":
            x0_pred = _pred_channels(out)
            base_pred, base_target = x0_pred, gt
        else:
            eps = _pred_channels(out)
            base_pred, base_target = eps, noise
            x0_pred = schedule.predict_x0_from_eps(x_t, t, eps)
        if loss_cfg is not None:
            pred_comp = _compose(mask, masked, x0_pred)
            rec = _compute_rec_losses(
                base_pred=base_pred,
                base_target=base_target,
                pred=pred_comp,
                gt=gt,
                mask=mask,
                t=t,
                schedule=schedule,
                prediction=prediction,
                cfg=loss_cfg,
                hole_bboxes=hole_bboxes,
                use_ssim=use_ssim,
                use_struct=use_struct,
            )
            loss_val = float(rec["mse"].item())
            for k, v in rec.items():
                rec_sums[k] = rec_sums.get(k, 0.0) + float(v.item()) * b
        else:
            loss_val = float(masked_mse_loss(base_pred, base_target, mask).item())
        total += loss_val * b
        count += b
        if image_metrics is not None:
            pred = schedule.inpaint_onestep(
                raw,
                mask,
                masked,
                y=y,
                t_value=infer_t,
                prediction=prediction,
                structure=structure,
            )
            image_metrics.update(pred, gt, mask)
            total_infer += masked_mse_loss(pred, gt, mask).item() * b

    denom = max(1, count)
    metrics: Dict[str, float] = {"val_loss": total / denom}
    for k, s in rec_sums.items():
        metrics[f"val_{k}"] = s / denom
    if image_metrics is not None:
        metrics["val_loss_infer"] = total_infer / denom
        metrics.update(image_metrics.compute())
    return metrics


def _format_duration(seconds: float) -> str:
    """Format elapsed seconds into a compact human-readable duration."""
    if seconds < 60:
        return f"{seconds:.1f}s"
    total = max(0, int(round(seconds)))
    hours, rem = divmod(total, 3600)
    minutes, secs = divmod(rem, 60)
    if hours > 0:
        return f"{hours}h {minutes:02d}m {secs:02d}s"
    return f"{minutes}m {secs:02d}s"


def _device_summary(device: torch.device, distributed: bool, world_size: int) -> str:
    """Describe compute device and GPU topology for log headers."""
    if device.type == "cuda" and torch.cuda.is_available():
        name = torch.cuda.get_device_name(device)
        gpus = f"{world_size}x GPU DDP" if distributed else "1x GPU"
        return f"cuda ({name}, {gpus})"
    return str(device)


def _format_loss_summary(args: argparse.Namespace) -> str:
    """Summarize enabled loss terms and MSE unlock thresholds."""
    parts = [f"charbonnier={float(args.charbonnier_weight):g}"]
    if float(args.x0_l1_weight) > 0:
        parts.append(f"x0_l1={float(args.x0_l1_weight):g}")
    if float(args.ssim_weight) > 0:
        w = float(args.ssim_weight)
        thr = float(args.ssim_mse_threshold)
        parts.append(f"ssim={w:g} (unlock<={thr:g})")
    for name, attr in (
        ("strat", "strat_weight"),
        ("insul", "insulation_weight"),
        ("grad", "grad_weight"),
        ("dist", "dist_weight"),
        ("spec", "spectral_weight"),
    ):
        val = float(getattr(args, attr))
        if val > 0:
            parts.append(f"{name}={val:g}")
    if float(args.adv_weight) > 0:
        w = float(args.adv_weight)
        thr = float(args.adv_mse_threshold)
        parts.append(f"adv={w:g} (unlock<={thr:g})")
        if float(args.fm_weight) > 0:
            parts.append(f"fm={float(args.fm_weight):g}")
    return " | ".join(parts)


def _active_stages(
    loss_cfg: LossConfig,
    ssim_unlocked: bool,
    struct_unlocked: bool,
    adv_unlocked: bool,
) -> str:
    """Return '+'-joined list of loss stages active in the current epoch."""
    stages = ["base"]
    if ssim_unlocked and loss_cfg.ssim_weight > 0:
        stages.append("ssim")
    if struct_unlocked and any(
        w > 0
        for w in (
            loss_cfg.strat_weight,
            loss_cfg.insulation_weight,
            loss_cfg.grad_weight,
            loss_cfg.dist_weight,
            loss_cfg.spectral_weight,
        )
    ):
        stages.append("struct")
    if adv_unlocked and loss_cfg.adv_weight > 0:
        stages.append("adv")
    return "+".join(stages)


def _format_train_metrics(
    metrics: Dict[str, float],
    loss_cfg: LossConfig,
    used_ssim: bool,
    used_struct: bool,
    used_adv: bool,
) -> str:
    """Format epoch training losses, omitting disabled or locked terms."""
    parts = [
        f"total={metrics['train_loss']:.4f}",
        f"mse={metrics['train_mse']:.4f}",
        f"base={metrics.get('train_base', float('nan')):.4f}",
    ]
    if loss_cfg.x0_l1_weight > 0:
        parts.append(f"x0_l1={metrics.get('train_x0_l1', float('nan')):.4f}")
    if used_ssim and loss_cfg.ssim_weight > 0:
        parts.append(f"ssim={metrics.get('train_ssim', float('nan')):.4f}")
    if used_struct:
        for label, key, weight in (
            ("strat", "train_strat", loss_cfg.strat_weight),
            ("insul", "train_insul", loss_cfg.insulation_weight),
            ("grad", "train_grad", loss_cfg.grad_weight),
            ("dist", "train_dist", loss_cfg.dist_weight),
            ("spec", "train_spec", loss_cfg.spectral_weight),
        ):
            if weight > 0:
                parts.append(f"{label}={metrics.get(key, float('nan')):.4f}")
    if used_adv and loss_cfg.adv_weight > 0:
        adv_g = metrics.get("train_adv_g", float("nan"))
        if loss_cfg.adaptive_adv:
            lam = metrics.get("train_adv_lam", 1.0)
            parts.append(f"adv_g={adv_g:.4f} (lam={lam:.1f})")
        else:
            parts.append(f"adv_g={adv_g:.4f}")
        if loss_cfg.fm_weight > 0:
            parts.append(f"fm={metrics.get('train_fm', float('nan')):.4f}")
        parts.append(f"adv_d={metrics.get('train_adv_d', float('nan')):.4f}")
    return " | ".join(parts)


def _enable_fast_cuda(device: torch.device) -> None:
    """Enable TF32 tensor-core math on CUDA without altering model/loss logic."""
    if device.type != "cuda":
        return
    torch.set_float32_matmul_precision("high")
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True


def _compile_dit_stages(raw_model: nn.Module) -> bool:
    """Compile heavy DiT/FFC/conv_head submodules in-place.

    Leaving ``decoder`` and ``hole_refine`` uncompiled keeps ``_adaptive_adv_lambda``
    differentiating only through the output head instead of the whole trunk, and
    in-place ``.compile()`` preserves ``state_dict()`` key names for EMA/checkpoints.
    """
    if not hasattr(torch, "compile"):
        return False
    for attr in ("ffc_encoder", "structure_ffc_encoder", "conv_head"):
        sub = getattr(raw_model, attr, None)
        if sub is not None:
            sub.compile()
    for list_attr in ("structure_blocks", "blocks", "cross_blocks", "lg_stage"):
        lst = getattr(raw_model, list_attr, None)
        if lst is not None:
            for blk in lst:
                blk.compile()
    return True


def _adaptive_adv_lambda(
    loss_rec: torch.Tensor,
    loss_adv: torch.Tensor,
    last_weight: torch.Tensor,
    lam_max: float,
) -> torch.Tensor:
    """VQGAN-style ``||grad rec|| / ||grad adv||`` at the generator's last layer."""
    g_rec = torch.autograd.grad(loss_rec, last_weight, retain_graph=True)[0]
    g_adv = torch.autograd.grad(loss_adv, last_weight, retain_graph=True)[0]
    lam = g_rec.norm() / (g_adv.norm() + 1.0e-4)
    return lam.clamp(0.0, lam_max).detach()


def _infinite_batches(
    loader: DataLoader,
    sampler: Optional[DistributedSampler] = None,
    start_epoch: int = 0,
):
    """Yield ``(batch, epoch_idx)`` forever, bumping sampler epoch each pass."""
    epoch = int(start_epoch)
    while True:
        if sampler is not None:
            sampler.set_epoch(epoch)
        if hasattr(loader.dataset, "set_epoch"):
            loader.dataset.set_epoch(epoch)
        for batch in loader:
            yield batch, epoch
        epoch += 1


def train_steps(
    model: nn.Module,
    disc: nn.Module,
    batch_iter,
    schedule: DiffusionSchedule,
    optimizer_g: torch.optim.Optimizer,
    optimizer_d: torch.optim.Optimizer,
    scheduler: Any,
    adv_loss: AdversarialLoss,
    device: torch.device,
    grad_clip: float,
    loss_cfg: LossConfig,
    num_steps: int,
    global_step: int = 0,
    use_adv: bool = False,
    use_ssim: bool = False,
    use_struct: bool = False,
    prediction: str = "x0",
    ema: Optional[ModelEma] = None,
    amp_dtype: Optional[torch.dtype] = None,
    log_every: int = 50,
    max_steps: Optional[int] = None,
) -> Tuple[Dict[str, float], int]:
    """Run ``num_steps`` optimizer updates from a cycling batch iterator."""
    model.train()
    disc.train()

    cfg = loss_cfg
    use_adv = bool(use_adv) and cfg.adv_weight > 0
    use_ssim = bool(use_ssim) and cfg.ssim_weight > 0
    use_struct = bool(use_struct)
    t_max_adv = int(cfg.adv_t_max_frac * schedule.num_timesteps)
    total_target = int(max_steps) if max_steps is not None else None

    sums: Dict[str, torch.Tensor] = {
        k: torch.zeros((), device=device, dtype=torch.float64)
        for k in (
            "mse",
            "base",
            "x0_l1",
            "ssim",
            "strat",
            "insul",
            "grad",
            "dist",
            "spec",
            "rec",
            "adv_g",
            "adv_lam",
            "fm",
            "adv_d",
            "total",
        )
    }
    n_batches = 0
    steps_done = 0
    end_step = global_step + max(0, int(num_steps))

    pbar = tqdm(
        total=max(0, int(num_steps)),
        desc=f"steps {global_step + 1}-{end_step}",
        leave=False,
    )

    while steps_done < int(num_steps):
        batch, _epoch = next(batch_iter)
        hole_bboxes = extract_hole_bboxes(batch["mask"])
        gt, mask, masked, structure = _prepare_batch(batch, device)
        b = gt.shape[0]
        t = schedule.sample_timesteps(b, device, high_t_bias=cfg.high_t_bias)
        x_t, noise = schedule.blind_q_sample(gt, mask, masked, t)
        if prediction == "x0":
            x_t, t = schedule.apply_zero_hole(x_t, t, mask, masked, cfg.zero_hole_prob)
        y = torch.zeros(b, dtype=torch.long, device=device)
        adv_w = (t <= t_max_adv).float() if use_adv else None
        has_adv = bool(adv_w.any().item()) if adv_w is not None else False

        optimizer_g.zero_grad(set_to_none=True)
        with _autocast(device, amp_dtype):
            out = model(_model_input(x_t, mask, masked), t, y, structure=structure)
        out = out.float()
        if prediction == "x0":
            x0_pred = _pred_channels(out)
            base_pred, base_target = x0_pred, gt
        else:
            eps = _pred_channels(out)
            base_pred, base_target = eps, noise
            x0_pred = schedule.predict_x0_from_eps(x_t, t, eps)
        pred = _compose(mask, masked, x0_pred)
        rec = _compute_rec_losses(
            base_pred=base_pred,
            base_target=base_target,
            pred=pred,
            gt=gt,
            mask=mask,
            t=t,
            schedule=schedule,
            prediction=prediction,
            cfg=cfg,
            hole_bboxes=hole_bboxes,
            use_ssim=use_ssim,
            use_struct=use_struct,
        )
        loss_mse = rec["mse"]
        loss_base = rec["base"]
        loss_x0_l1 = rec["x0_l1"]
        loss_ssim = rec["ssim"]
        loss_strat = rec["strat"]
        loss_insul = rec["insul"]
        loss_grad = rec["grad"]
        loss_dist = rec["dist"]
        loss_spec = rec["spec"]
        loss_rec = rec["rec"]

        zero = pred.new_zeros(())
        loss_fm = zero
        if use_adv:
            raw_d = unwrap_model(disc)
            if cfg.fm_weight > 0:
                fake_logits, fake_feats = raw_d(
                    _disc_input(pred, mask, masked), return_feats=True
                )
                with torch.no_grad():
                    _, real_feats = raw_d(
                        _disc_input(gt, mask, masked), return_feats=True
                    )
                loss_fm = feature_matching_loss(
                    fake_feats, real_feats, sample_weight=adv_w
                )
            else:
                fake_logits = raw_d(_disc_input(pred, mask, masked))
            loss_adv_g = adv_loss.g_loss(fake_logits, sample_weight=adv_w)
        else:
            loss_adv_g = zero

        adv_lam = pred.new_ones(())
        if use_adv and cfg.adaptive_adv and has_adv:
            adv_lam = _adaptive_adv_lambda(
                loss_rec,
                loss_adv_g,
                unwrap_model(model).decoder.net[-1].weight,
                cfg.adv_lambda_max,
            )
        loss_g = (
            loss_rec + cfg.adv_weight * adv_lam * loss_adv_g + cfg.fm_weight * loss_fm
        )
        loss_g.backward()
        if grad_clip > 0:
            nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
        optimizer_g.step()
        if ema is not None:
            ema.update(model)

        if use_adv:
            optimizer_d.zero_grad(set_to_none=True)
            raw_d = unwrap_model(disc)
            real_in = _disc_input(gt, mask, masked)
            fake_in = _disc_input(pred.detach(), mask, masked)
            do_r1 = cfg.d_r1_gamma > 0 and (global_step % max(1, cfg.d_r1_every) == 0)
            if do_r1:
                real_in = real_in.detach().requires_grad_(True)
                real_logits = raw_d(real_in)
                fake_logits = raw_d(fake_in)
            else:
                real_logits, fake_logits = raw_d(
                    torch.cat([real_in, fake_in], dim=0)
                ).chunk(2, dim=0)
            loss_d = adv_loss.d_loss(real_logits, fake_logits, sample_weight=adv_w)
            if do_r1:
                loss_d = loss_d + 0.5 * cfg.d_r1_gamma * r1_penalty(
                    real_logits, real_in
                )
            loss_d.backward()
            if grad_clip > 0:
                nn.utils.clip_grad_norm_(disc.parameters(), grad_clip)
            optimizer_d.step()
        else:
            loss_d = zero

        scheduler.step()
        global_step += 1
        steps_done += 1
        batch_losses = {
            "mse": loss_mse,
            "base": loss_base,
            "x0_l1": loss_x0_l1,
            "ssim": loss_ssim,
            "strat": loss_strat,
            "insul": loss_insul,
            "grad": loss_grad,
            "dist": loss_dist,
            "spec": loss_spec,
            "rec": loss_rec,
            "adv_g": loss_adv_g,
            "adv_lam": adv_lam,
            "fm": loss_fm,
            "adv_d": loss_d,
            "total": loss_g,
        }
        for key, value in batch_losses.items():
            sums[key] += value.detach().to(torch.float64)
        n_batches += 1
        pbar.update(1)
        if log_every > 0 and (
            global_step % log_every == 0 or steps_done == int(num_steps)
        ):
            postfix = {
                "step": f"{global_step}"
                + (f"/{total_target}" if total_target else ""),
                "loss": f"{float(loss_g.item()):.4f}",
                "mse": f"{float(loss_mse.item()):.4f}",
                "lr": f"{optimizer_g.param_groups[0]['lr']:.2e}",
            }
            if use_ssim:
                postfix["ssim"] = f"{float(loss_ssim.item()):.4f}"
            if use_struct and cfg.strat_weight > 0:
                postfix["strat"] = f"{float(loss_strat.item()):.4f}"
            if use_adv:
                postfix["adv_g"] = f"{float(loss_adv_g.item()):.4f}"
            pbar.set_postfix(postfix)

    pbar.close()
    denom = max(1, n_batches)
    metrics = {f"train_{k}": float(v.item()) / denom for k, v in sums.items()}
    metrics["train_loss"] = metrics.pop("train_total")
    return metrics, global_step


def save_checkpoint(
    path: str,
    model: nn.Module,
    disc: nn.Module,
    optimizer_g: torch.optim.Optimizer,
    optimizer_d: torch.optim.Optimizer,
    scheduler: Any,
    epoch: int,
    best_score: float,
    metrics: Optional[Dict[str, float]] = None,
    adv_unlocked: bool = False,
    ssim_unlocked: bool = False,
    struct_unlocked: bool = False,
    ema: Optional[ModelEma] = None,
    global_step: int = 0,
    sel_history: Optional[List[Dict[str, float]]] = None,
    best_epoch: Optional[int] = None,
) -> None:
    """Save full training checkpoint (unwraps DDP)."""
    parent = os.path.dirname(path)
    if parent:
        os.makedirs(parent, exist_ok=True)
    torch.save(
        {
            "epoch": epoch,
            "best_score": best_score,
            "best_val": best_score,  # alias for older resume paths
            "adv_unlocked": bool(adv_unlocked),
            "ssim_unlocked": bool(ssim_unlocked),
            "struct_unlocked": bool(struct_unlocked),
            "global_step": int(global_step),
            "sel_history": list(sel_history or []),
            "best_epoch": best_epoch,  # legacy alias (= best_step)
            "best_step": best_epoch,
            "ema": ema.state_dict() if ema is not None else None,
            "model": unwrap_model(model).state_dict(),
            "disc": unwrap_model(disc).state_dict(),
            "optimizer": optimizer_g.state_dict(),
            "optimizer_g": optimizer_g.state_dict(),
            "optimizer_d": optimizer_d.state_dict(),
            "scheduler": scheduler.state_dict() if scheduler is not None else None,
            "metrics": metrics or {},
        },
        path,
    )


def save_best_weights(
    path: str,
    model: nn.Module,
    epoch: int,
    score: float,
    metrics: Optional[Dict[str, float]] = None,
) -> None:
    """Save best DiT weights (criteria: masked PSNR/SSIM/FID selection score).

    ``model`` is the EMA copy when EMA is enabled, so inference loads EMA weights
    from the usual ``model`` key without any extra handling.
    """
    parent = os.path.dirname(path)
    if parent:
        os.makedirs(parent, exist_ok=True)
    m = metrics or {}
    torch.save(
        {
            "epoch": epoch,
            "best_score": score,
            "val_loss": float(m.get("val_loss", float("nan"))),
            "psnr_masked": float(m.get("psnr_masked", float("nan"))),
            "ssim_masked": float(m.get("ssim_masked", float("nan"))),
            "fid_masked": float(m.get("fid_masked", float("nan"))),
            "model": unwrap_model(model).state_dict(),
        },
        path,
    )


def train(args: argparse.Namespace) -> None:
    distributed = bool(args.distributed)
    if distributed:
        enabled, rank, local_rank, world_size = init_distributed()
        distributed = enabled
    else:
        rank, local_rank, world_size = 0, 0, 1

    main = is_main_process(rank)
    if distributed and torch.cuda.is_available():
        device = torch.device(f"cuda:{local_rank}")
    else:
        device = torch.device(
            args.device if torch.cuda.is_available() or args.device == "cpu" else "cpu"
        )
    _enable_fast_cuda(device)

    if main:
        os.makedirs(args.output_dir, exist_ok=True)
        os.makedirs(args.checkpoint_dir, exist_ok=True)
        os.makedirs(os.path.join(args.output_dir, "viz"), exist_ok=True)

    viz_dir = os.path.join(args.output_dir, "viz")
    log_path = args.log_path or os.path.join(args.output_dir, "train.log")
    ckpt_path = os.path.join(args.checkpoint_dir, "checkpoint.pt")
    best_path = os.path.join(args.checkpoint_dir, "best_model.pt")
    pareto_dir = os.path.join(args.checkpoint_dir, "pareto")
    best_selection = str(args.best_selection).strip().lower()
    if best_selection not in ("balanced", "weighted"):
        raise ValueError(
            f"best_selection must be 'balanced' or 'weighted', got {best_selection!r}"
        )
    val_csv = (
        args.val_metrics_csv
        if isinstance(args.val_metrics_csv, str) and args.val_metrics_csv
        else os.path.join(args.output_dir, "val_metrics.csv")
    )
    loss_csv = (
        args.loss_csv
        if isinstance(args.loss_csv, str) and args.loss_csv
        else os.path.join(args.output_dir, "train_val_loss.csv")
    )
    loss_plot = (
        args.loss_plot
        if isinstance(args.loss_plot, str) and args.loss_plot
        else os.path.join(args.output_dir, "train_val_loss_plot.png")
    )

    val_fields = [
        "step",
        "val_loss",
        "psnr_masked",
        "ssim_masked",
        "fid_masked",
        "hicrep_masked",
        "val_loss_infer",
    ]
    loss_fields = ["step", "train_mse", "val_mse"]

    run_t0 = time.perf_counter()
    if main:
        cfg_part = f"config={args.config} | " if getattr(args, "config", None) else ""
        write_log(
            f"Run started | {cfg_part}"
            f"device={_device_summary(device, distributed, world_size)} | "
            f"output={args.output_dir}",
            log_path,
        )
        subset_part = (
            f" | subset={float(args.subset_fraction):g}"
            if float(args.subset_fraction) < 1.0
            else ""
        )
        test_sparse_part = (
            f" | test_max_zero_frac={float(args.test_max_zero_frac):g}"
            if float(args.test_max_zero_frac) < 1.0
            else " | test_sparse=all"
        )
        write_log(
            f"Data  | dir={args.img_dir} | img={args.image_size}px "
            f"mask={args.mask_size} ({args.mask_placement}) | "
            f"batch_size={args.batch_size} | workers={args.num_workers} | "
            f"seed={args.seed}{subset_part}{test_sparse_part}",
            log_path,
        )

    loaders, samplers = build_dataloaders(
        img_dir=args.img_dir,
        batch_size=args.batch_size,
        image_size=args.image_size,
        mask_size=args.mask_size,
        mask_placement=args.mask_placement,
        num_workers=args.num_workers,
        seed=args.seed,
        subset_fraction=float(args.subset_fraction),
        test_max_zero_frac=float(args.test_max_zero_frac),
        distributed=distributed,
        rank=rank,
        world_size=world_size,
        record_prefix=args.record_prefix,
        train_records=args.train_records,
        val_records=args.val_records,
        test_records=args.test_records,
        log_path=log_path if main else None,
    )
    n_val = len(loaders["val"].dataset)

    viz_indices = select_fixed_indices(
        n_dataset=n_val,
        n_samples=args.num_visualization_samples,
        seed=args.seed,
    )

    drop = float(args.dropout)
    model = DiffusionTransformer(
        img_size=args.image_size,
        patch_size=args.patch_size,
        in_channels=3,
        hidden_size=args.hidden_size,
        depth=args.depth,
        num_heads=args.num_heads,
        # num_classes=1 means there is nothing to guide; no CFG label dropout.
        class_dropout_prob=0.0,
        num_classes=1,
        learn_sigma=args.learn_sigma,
        attn_drop=0.0,
        proj_drop=drop,
        ffc_blocks=args.ffc_blocks,
        ffc_ratio_global=args.ffc_ratio_global,
        ffc_downsample=args.ffc_downsample,
        stem_channels=args.stem_channels,
        mid_channels=args.mid_channels,
        mask_attn_bias=args.mask_attn_bias,
        structure_depth=args.structure_depth,
        lg_blocks=args.lg_blocks,
        lg_window=args.lg_window,
        lg_pool=args.lg_pool,
        conv_head_blocks=args.conv_head_blocks,
    ).to(device)
    # Conditional PatchGAN: [map, mask, masked].
    disc = PatchDiscriminator(in_channels=3).to(device)
    adv_loss = AdversarialLoss(
        real_label=float(args.adv_real_label),
        fake_label=float(args.adv_fake_label),
    )
    schedule = DiffusionSchedule(num_timesteps=args.num_timesteps).to(device)
    image_metrics = ValImageMetrics().to(device) if main else None
    prediction = str(args.prediction).strip().lower()
    if prediction not in ("x0", "eps"):
        raise ValueError(f"prediction must be 'x0' or 'eps', got {prediction!r}")
    infer_t = int(args.infer_t)

    loss_cfg = LossConfig(
        charbonnier_weight=float(args.charbonnier_weight),
        charbonnier_eps=float(args.charbonnier_eps),
        x0_l1_weight=float(args.x0_l1_weight),
        x0_l1_t_max_frac=float(args.x0_l1_t_max_frac),
        ssim_weight=float(args.ssim_weight),
        ssim_t_max_frac=float(args.ssim_t_max_frac),
        strat_weight=float(args.strat_weight),
        insulation_weight=float(args.insulation_weight),
        insulation_window=int(args.insulation_window),
        grad_weight=float(args.grad_weight),
        dist_weight=float(args.dist_weight),
        spectral_weight=float(args.spectral_weight),
        struct_t_max_frac=float(args.struct_t_max_frac),
        adv_weight=float(args.adv_weight),
        adv_t_max_frac=float(args.adv_t_max_frac),
        adaptive_adv=bool(args.adaptive_adv),
        adv_lambda_max=float(args.adv_lambda_max),
        fm_weight=float(args.fm_weight),
        min_snr_gamma=float(args.min_snr_gamma),
        high_t_bias=float(args.high_t_bias),
        zero_hole_prob=float(args.zero_hole_prob),
        d_r1_gamma=float(args.d_r1_gamma),
        d_r1_every=int(args.d_r1_every),
    )
    amp_dtype = _amp_dtype(bool(args.use_amp), device)

    n_params = sum(p.numel() for p in model.parameters())
    n_disc_params = sum(p.numel() for p in disc.parameters())
    n_total_params = n_params + n_disc_params
    n_trainable_params = sum(
        p.numel() for p in model.parameters() if p.requires_grad
    ) + sum(p.numel() for p in disc.parameters() if p.requires_grad)
    if main:
        amp_label = (
            str(amp_dtype).replace("torch.", "") if amp_dtype is not None else "fp32"
        )
        write_log(
            f"Model | params={n_total_params / 1e6:.2f}M "
            f"(trainable={n_trainable_params / 1e6:.2f}M, "
            f"DiT={n_params / 1e6:.1f}M, Disc={n_disc_params / 1e6:.2f}M) | "
            f"{args.image_size}px patch={args.patch_size} depth={args.depth} "
            f"hidden={args.hidden_size} heads={args.num_heads} | "
            f"pred={prediction} T={args.num_timesteps} | amp={amp_label}",
            log_path,
        )
        sel_detail = (
            f"balanced (min_step={args.best_min_step})"
            if best_selection == "balanced"
            else f"weighted (min_step={args.best_min_step})"
        )
        write_log(
            f"Optim | max_steps={args.max_steps} eval_every={args.eval_every} "
            f"save_every={args.save_every} log_every={args.log_every} | "
            f"lr={args.lr:g}->{args.min_lr:g} d_lr={float(args.d_lr):g} "
            f"wd={args.weight_decay:g} warmup_steps={args.warmup_steps} "
            f"grad_clip={args.grad_clip:g} | ema={float(args.ema_decay):g} | "
            f"selection={sel_detail}",
            log_path,
        )
        write_log(f"Loss  | {_format_loss_summary(args)}", log_path)

    if distributed:
        model = DDP(
            model,
            device_ids=[local_rank],
            output_device=local_rank,
            broadcast_buffers=False,
        )
        disc = DDP(
            disc,
            device_ids=[local_rank],
            output_device=local_rank,
            broadcast_buffers=False,
        )

    ema = (
        ModelEma(model, decay=float(args.ema_decay)).to(device)
        if float(args.ema_decay) > 0.0
        else None
    )
    # EMA weights are what inference loads, so validate and select on them.
    eval_model: nn.Module = ema.module if ema is not None else model

    optimizer_g = torch.optim.AdamW(
        param_groups(model, args.weight_decay),
        lr=args.lr,
        betas=(0.9, 0.95),
    )
    optimizer_d = torch.optim.AdamW(
        param_groups(disc, args.weight_decay),
        lr=float(args.d_lr),
        betas=(0.9, 0.95),
    )
    scheduler = build_warmup_cosine_scheduler(
        optimizer_g,
        warmup_steps=int(args.warmup_steps),
        total_steps=int(args.max_steps),
        min_lr=args.min_lr,
        base_lr=args.lr,
    )

    best_score = float("-inf")
    evals_no_improve = 0
    ssim_unlocked = False
    adv_unlocked = False
    struct_unlocked = False
    global_step = 0
    sel_history: List[Dict[str, float]] = []
    best_step: Optional[int] = None
    error_specs = _enabled_error_specs(loss_cfg)
    error_titles = dict(error_specs)
    hist_steps: list[int] = []
    hist_errors: Dict[str, Tuple[List[float], List[float]]] = {
        k: ([], []) for k, _ in error_specs
    }
    max_steps = int(args.max_steps)
    eval_every = max(1, int(args.eval_every))
    save_every = max(1, int(args.save_every))
    log_every = max(1, int(args.log_every))

    if args.resume and os.path.isfile(args.resume):
        ckpt = torch.load(args.resume, map_location=device)
        # Drop absolute sincos tables removed by 2D RoPE (pre-RoPE cwm5 ckpts).
        model_state = {
            k: v
            for k, v in ckpt["model"].items()
            if k not in ("pos_embed", "structure_pos_embed")
        }
        unwrap_model(model).load_state_dict(model_state, strict=False)
        if "disc" in ckpt:
            unwrap_model(disc).load_state_dict(ckpt["disc"])
        opt_g = ckpt.get("optimizer_g", ckpt.get("optimizer"))
        if opt_g is not None:
            optimizer_g.load_state_dict(opt_g)
        if ckpt.get("optimizer_d") is not None:
            optimizer_d.load_state_dict(ckpt["optimizer_d"])
        if ckpt.get("scheduler") is not None:
            scheduler.load_state_dict(ckpt["scheduler"])
        if "best_score" in ckpt:
            best_score = float(ckpt["best_score"])
        elif "best_val" in ckpt:
            # Older ckpts stored min val_loss; force re-compete on masked score.
            best_score = float("-inf")
        ssim_unlocked = bool(ckpt.get("ssim_unlocked", False))
        adv_unlocked = bool(ckpt.get("adv_unlocked", False))
        struct_unlocked = bool(ckpt.get("struct_unlocked", ssim_unlocked))
        global_step = int(ckpt.get("global_step", 0))
        sel_history = list(ckpt.get("sel_history") or [])
        # Normalize legacy epoch-keyed history into step keys.
        for row in sel_history:
            if "step" not in row and "epoch" in row:
                row["step"] = int(row["epoch"])
        best_step = ckpt.get("best_step", ckpt.get("best_epoch"))
        if ema is not None and ckpt.get("ema") is not None:
            ema_state = {
                k: v
                for k, v in ckpt["ema"].items()
                if k not in ("pos_embed", "structure_pos_embed")
            }
            ema.module.load_state_dict(ema_state, strict=False)
        if main:
            best_part = (
                f"best_score={best_score:.4f} (step {best_step})"
                if best_step is not None and math.isfinite(best_score)
                else "best_score=none"
            )
            write_log(
                f"Resumed at step={global_step:,}/{max_steps:,} | "
                f"{best_part} | ckpt={args.resume}",
                log_path,
            )

    if device.type == "cuda":
        compiled = _compile_dit_stages(unwrap_model(model))
        if main and compiled:
            write_log("Enabled torch.compile on DiT stages", log_path)

    train_t0 = time.perf_counter()
    # Resume mid-epoch sampler state approximately from completed steps.
    resume_epoch = global_step // max(1, len(loaders["train"]))
    batch_iter = _infinite_batches(
        loaders["train"], samplers["train"], start_epoch=resume_epoch
    )

    while global_step < max_steps:
        chunk_t0 = time.perf_counter()
        chunk_used_ssim = ssim_unlocked
        chunk_used_struct = struct_unlocked
        chunk_used_adv = adv_unlocked
        steps_this = min(eval_every, max_steps - global_step)
        if main:
            stages = _active_stages(
                loss_cfg, chunk_used_ssim, chunk_used_struct, chunk_used_adv
            )
            write_log(
                f"Train steps {global_step + 1}-{global_step + steps_this}/"
                f"{max_steps} | lr={optimizer_g.param_groups[0]['lr']:.2e} | "
                f"active={stages}",
                log_path,
            )
        metrics, global_step = train_steps(
            model=model,
            disc=disc,
            batch_iter=batch_iter,
            schedule=schedule,
            optimizer_g=optimizer_g,
            optimizer_d=optimizer_d,
            scheduler=scheduler,
            adv_loss=adv_loss,
            device=device,
            grad_clip=args.grad_clip,
            loss_cfg=loss_cfg,
            num_steps=steps_this,
            global_step=global_step,
            use_adv=chunk_used_adv,
            use_ssim=chunk_used_ssim,
            use_struct=chunk_used_struct,
            prediction=prediction,
            ema=ema,
            amp_dtype=amp_dtype,
            log_every=log_every,
            max_steps=max_steps,
        )

        mean_train_mse = float(metrics["train_mse"])
        if not ssim_unlocked and mean_train_mse <= float(args.ssim_mse_threshold):
            ssim_unlocked = True
            struct_unlocked = True
            if main:
                thr = float(args.ssim_mse_threshold)
                write_log(
                    f"  Stage unlocked: SSIM & structure losses "
                    f"(train_mse={mean_train_mse:.4f} <= {thr:g})",
                    log_path,
                )
        if not adv_unlocked and mean_train_mse <= float(args.adv_mse_threshold):
            adv_unlocked = True
            if main:
                thr = float(args.adv_mse_threshold)
                write_log(
                    f"  Stage unlocked: adversarial loss "
                    f"(train_mse={mean_train_mse:.4f} <= {thr:g})",
                    log_path,
                )

        if distributed:
            flags = torch.tensor(
                [
                    1 if ssim_unlocked else 0,
                    1 if adv_unlocked else 0,
                    1 if struct_unlocked else 0,
                ],
                device=device,
                dtype=torch.int32,
            )
            dist.broadcast(flags, src=0)
            ssim_unlocked = bool(flags[0].item())
            adv_unlocked = bool(flags[1].item())
            struct_unlocked = bool(flags[2].item())

        barrier()
        if main:
            val_metrics = evaluate(
                eval_model,
                loaders["val"],
                schedule,
                device,
                image_metrics=image_metrics,
                prediction=prediction,
                infer_t=infer_t,
                loss_cfg=loss_cfg,
                use_ssim=chunk_used_ssim,
                use_struct=chunk_used_struct,
            )
            val_loss = float(val_metrics["val_loss"])
            metrics.update(val_metrics)
            lr = optimizer_g.param_groups[0]["lr"]
            metrics["lr"] = lr
            sel_score = masked_selection_score(
                val_metrics,
                w_psnr=float(args.best_psnr_weight),
                w_ssim=float(args.best_ssim_weight),
                w_fid=float(args.best_fid_weight),
            )
            metrics["sel_score"] = sel_score

            def _fmt4(key: str, src: Dict[str, float]) -> str:
                if key not in src:
                    return ""
                return f"{float(src[key]):.4f}"

            append_csv_row(
                val_csv,
                {
                    "step": global_step,
                    "val_loss": f"{val_loss:.4f}",
                    "psnr_masked": _fmt4("psnr_masked", val_metrics),
                    "ssim_masked": _fmt4("ssim_masked", val_metrics),
                    "fid_masked": _fmt4("fid_masked", val_metrics),
                    "hicrep_masked": _fmt4("hicrep_masked", val_metrics),
                    "val_loss_infer": _fmt4("val_loss_infer", val_metrics),
                },
                val_fields,
            )
            append_csv_row(
                loss_csv,
                {
                    "step": global_step,
                    "train_mse": f"{float(metrics['train_mse']):.4f}",
                    "val_mse": f"{val_loss:.4f}",
                },
                loss_fields,
            )
            hist_steps.append(global_step)
            for key, _ in error_specs:
                tr_list, va_list = hist_errors[key]
                inactive = (key == "ssim" and not chunk_used_ssim) or (
                    key in ("strat", "insul", "grad", "dist", "spec")
                    and not chunk_used_struct
                )
                if inactive:
                    tr_list.append(float("nan"))
                    va_list.append(float("nan"))
                else:
                    tr_list.append(float(metrics.get(f"train_{key}", float("nan"))))
                    va_list.append(float(val_metrics.get(f"val_{key}", float("nan"))))
            plot_train_val_errors(
                hist_steps,
                hist_errors,
                loss_plot,
                titles=error_titles,
                separate_dir=os.path.join(
                    os.path.dirname(loss_plot) or ".", "loss_plots"
                ),
            )

            chunk_elapsed = time.perf_counter() - chunk_t0
            dur = _format_duration(chunk_elapsed)
            write_log(
                f"Eval at step {global_step}/{max_steps} finished in {dur} | "
                f"lr={lr:.2e}",
                log_path,
            )
            train_msg = _format_train_metrics(
                metrics,
                loss_cfg=loss_cfg,
                used_ssim=chunk_used_ssim,
                used_struct=chunk_used_struct,
                used_adv=chunk_used_adv,
            )
            write_log(f"  Train | {train_msg}", log_path)
            write_log(
                f"  Val   | mse={val_loss:.4f} | "
                f"PSNR={val_metrics.get('psnr_masked', float('nan')):.2f} | "
                f"SSIM={val_metrics.get('ssim_masked', float('nan')):.3f} | "
                f"FID={val_metrics.get('fid_masked', float('nan')):.1f} | "
                f"HiCRep={val_metrics.get('hicrep_masked', float('nan')):.3f} | "
                f"score={sel_score:.3f}",
                log_path,
            )

            viz_current = False
            if best_selection == "balanced":
                sel_history.append(
                    {
                        "step": int(global_step),
                        "epoch": int(global_step),  # legacy alias for older tools
                        "psnr": float(val_metrics.get("psnr_masked", float("nan"))),
                        "ssim": float(val_metrics.get("ssim_masked", float("nan"))),
                        "fid": float(val_metrics.get("fid_masked", float("nan"))),
                    }
                )
                new_best, best_norm, front = balanced_pick(
                    sel_history, min_step=int(args.best_min_step)
                )
                os.makedirs(pareto_dir, exist_ok=True)

                def _pareto_file(step: int) -> str:
                    return os.path.join(pareto_dir, f"step_{step:07d}.pt")

                if global_step in front:
                    save_best_weights(
                        _pareto_file(global_step),
                        eval_model,
                        global_step,
                        sel_score,
                        val_metrics,
                    )
                for fname in os.listdir(pareto_dir):
                    if not (
                        (fname.startswith("step_") or fname.startswith("epoch_"))
                        and fname.endswith(".pt")
                    ):
                        continue
                    try:
                        stem = fname[len("step_") : -len(".pt")] if fname.startswith("step_") else fname[len("epoch_") : -len(".pt")]
                        e = int(stem)
                    except ValueError:
                        continue
                    if e not in front:
                        os.remove(os.path.join(pareto_dir, fname))

                improved = (
                    new_best is not None
                    and new_best != best_step
                    and os.path.isfile(_pareto_file(new_best))
                )
                if improved:
                    best_step = new_best
                    best_score = min(best_norm.values())
                    shutil.copyfile(_pareto_file(best_step), best_path)
                    viz_current = best_step == global_step
                elif best_norm:
                    best_score = min(best_norm.values())
                if front and best_norm:
                    norm_str = ", ".join(f"{k}={v:.3f}" for k, v in best_norm.items())
                    write_log(
                        f"  Pareto | front={front} | best_step={best_step} "
                        f"({norm_str})",
                        log_path,
                    )
            else:
                improved = sel_score > best_score
                if improved:
                    best_score = sel_score
                    best_step = global_step
                    save_best_weights(
                        best_path, eval_model, global_step, best_score, val_metrics
                    )
                    viz_current = True

            if improved:
                evals_no_improve = 0
                viz_msg = ""
                if viz_current:
                    viz_path = os.path.join(
                        viz_dir, f"best_step_{global_step:07d}.png"
                    )
                    visualize_gt_masked_pred(
                        model=unwrap_model(eval_model),
                        dataset=loaders["val"].dataset,
                        indices=viz_indices,
                        schedule=schedule,
                        device=device,
                        out_path=viz_path,
                        epoch=global_step,
                        prediction=prediction,
                        infer_t=infer_t,
                    )
                    viz_msg = f" | viz={viz_path}"
                best_row = next(
                    (
                        h
                        for h in sel_history
                        if int(h.get("step", h.get("epoch", -1))) == best_step
                    ),
                    None,
                )
                if best_row is None:
                    best_row = {
                        "psnr": val_metrics.get("psnr_masked", float("nan")),
                        "ssim": val_metrics.get("ssim_masked", float("nan")),
                        "fid": val_metrics.get("fid_masked", float("nan")),
                    }
                write_log(
                    f"  New best | step={best_step} | score={best_score:.4f} "
                    f"(PSNR={float(best_row['psnr']):.2f}, "
                    f"SSIM={float(best_row['ssim']):.3f}, "
                    f"FID={float(best_row['fid']):.1f})"
                    f"{viz_msg}",
                    log_path,
                )
            else:
                evals_no_improve += 1

            do_save = (
                global_step % save_every == 0
                or improved
                or global_step >= max_steps
            )
            if do_save:
                save_checkpoint(
                    ckpt_path,
                    model,
                    disc,
                    optimizer_g,
                    optimizer_d,
                    scheduler,
                    global_step,
                    best_score,
                    metrics,
                    adv_unlocked=adv_unlocked,
                    ssim_unlocked=ssim_unlocked,
                    struct_unlocked=struct_unlocked,
                    ema=ema,
                    global_step=global_step,
                    sel_history=sel_history,
                    best_epoch=best_step,
                )
                write_log(f"  Saved checkpoint -> {ckpt_path}", log_path)

            stop = args.patience > 0 and evals_no_improve >= args.patience
            if stop:
                write_log(
                    f"Early stopping at step {global_step} "
                    f"(no improvement for {args.patience} evals)",
                    log_path,
                )
        else:
            stop = False
            improved = False

        barrier()

        # broadcast early-stop decision
        if distributed:
            flag = torch.tensor(
                [1 if (main and stop) else 0], device=device, dtype=torch.int32
            )
            dist.broadcast(flag, src=0)
            stop = bool(flag.item())
        if stop:
            break

    if main:
        test_metrics = evaluate(
            eval_model,
            loaders["test"],
            schedule,
            device,
            image_metrics=image_metrics,
            prediction=prediction,
            infer_t=infer_t,
        )
        train_elapsed = time.perf_counter() - train_t0
        run_elapsed = time.perf_counter() - run_t0
        best_str = (
            f"best_step={best_step} (score={best_score:.4f})"
            if best_step is not None and math.isfinite(best_score)
            else "best_step=none"
        )
        write_log(
            f"Test  | mse={test_metrics['val_loss']:.4f} | "
            f"PSNR={test_metrics.get('psnr_masked', float('nan')):.2f} | "
            f"SSIM={test_metrics.get('ssim_masked', float('nan')):.3f} | "
            f"FID={test_metrics.get('fid_masked', float('nan')):.1f} | "
            f"HiCRep={test_metrics.get('hicrep_masked', float('nan')):.3f} | "
            f"{best_str}",
            log_path,
        )
        write_log(
            f"Run finished | train_time={_format_duration(train_elapsed)} | "
            f"total_time={_format_duration(run_elapsed)} | log={log_path}",
            log_path,
        )
        append_csv_row(
            os.path.join(args.output_dir, "test_metrics.csv"),
            {
                "psnr_masked": f"{test_metrics.get('psnr_masked', float('nan')):.4f}",
                "ssim_masked": f"{test_metrics.get('ssim_masked', float('nan')):.4f}",
                "fid_masked": f"{test_metrics.get('fid_masked', float('nan')):.4f}",
                "hicrep_masked": f"{test_metrics.get('hicrep_masked', float('nan')):.4f}",
                "test_loss": f"{test_metrics['val_loss']:.4f}",
                "best_score": f"{best_score:.4f}",
            },
            [
                "psnr_masked",
                "ssim_masked",
                "fid_masked",
                "hicrep_masked",
                "test_loss",
                "best_score",
            ],
        )

    cleanup_distributed()


def parse_args(argv: Optional[list[str]] = None) -> argparse.Namespace:
    pre = argparse.ArgumentParser(add_help=False)
    pre.add_argument("--config", type=str, default=str(DEFAULT_CONFIG_PATH))
    pre_args, _ = pre.parse_known_args(argv)
    d = config_to_train_defaults(load_config(pre_args.config))

    p = argparse.ArgumentParser(description="Train Diffusion Vision Transformer (Hi-C)")
    p.add_argument("--config", type=str, default=str(DEFAULT_CONFIG_PATH))
    p.add_argument(
        "--record-prefix",
        type=str,
        default=d["record_prefix"],
        help="Fallback prefix → {prefix}.train/.val/.test when split paths unset.",
    )
    p.add_argument(
        "--train-records",
        type=str,
        default=d["train_records"],
        help="Exclusive train record file (.train). Overrides --record-prefix.",
    )
    p.add_argument(
        "--val-records",
        type=str,
        default=d["val_records"],
        help="Exclusive val record file (.val). Overrides --record-prefix.",
    )
    p.add_argument(
        "--test-records",
        type=str,
        default=d["test_records"],
        help="Exclusive test record file (.test). Overrides --record-prefix.",
    )
    p.add_argument("--img-dir", type=str, default=d["img_dir"])
    p.add_argument("--output-dir", type=str, default=d["output_dir"])
    p.add_argument("--checkpoint-dir", type=str, default=d["checkpoint_dir"])
    p.add_argument("--log-path", type=str, default=d["log_path"])
    p.add_argument("--device", type=str, default=d["device"])
    p.add_argument(
        "--distributed", action="store_true", help="Enable DDP (use torchrun)"
    )
    p.add_argument("--max-steps", type=int, default=d["max_steps"])
    p.add_argument("--eval-every", type=int, default=d["eval_every"])
    p.add_argument("--log-every", type=int, default=d["log_every"])
    p.add_argument("--batch-size", type=int, default=d["batch_size"])
    p.add_argument("--lr", type=float, default=d["lr"])
    p.add_argument("--min-lr", type=float, default=d["min_lr"])
    p.add_argument("--weight-decay", type=float, default=d["weight_decay"])
    p.add_argument("--warmup-steps", type=int, default=d["warmup_steps"])
    p.add_argument("--grad-clip", type=float, default=d["grad_clip"])
    p.add_argument(
        "--patience",
        type=int,
        default=d["patience"],
        help="Early-stop after N evals without improvement; 0 disables.",
    )
    p.add_argument(
        "--save-every",
        type=int,
        default=d["save_every"],
        help="Checkpoint every N steps (also saved on new best / final).",
    )
    p.add_argument(
        "--ema-decay",
        type=float,
        default=d["ema_decay"],
        help="EMA decay for eval/checkpoint weights; 0 disables EMA.",
    )
    p.add_argument(
        "--use-amp",
        action=argparse.BooleanOptionalAction,
        default=d["use_amp"],
        help="bf16 autocast for the backbone (losses and FFTs stay fp32).",
    )
    p.add_argument(
        "--min-snr-gamma",
        type=float,
        default=d["min_snr_gamma"],
        help="Min-SNR-gamma loss weighting; 0 disables (uniform over t).",
    )
    p.add_argument(
        "--high-t-bias",
        type=float,
        default=d["high_t_bias"],
        help="Fraction of samples drawn from the top decile of t (matches infer_t).",
    )
    p.add_argument(
        "--zero-hole-prob",
        type=float,
        default=d["zero_hole_prob"],
        help="Fraction of samples trained at t=T-1 with a zeroed hole (one-step infer input).",
    )
    p.add_argument(
        "--charbonnier-weight",
        type=float,
        default=d["charbonnier_weight"],
        help="Weight for the masked Charbonnier base reconstruction loss.",
    )
    p.add_argument(
        "--charbonnier-eps",
        type=float,
        default=d["charbonnier_eps"],
        help="Charbonnier epsilon (smaller = closer to L1).",
    )
    p.add_argument(
        "--strat-weight",
        type=float,
        default=d["strat_weight"],
        help="Weight for per-stratum correlation loss (differentiable HiCRep/SCC).",
    )
    p.add_argument(
        "--insulation-weight",
        type=float,
        default=d["insulation_weight"],
        help="Weight for the insulation-score (TAD boundary) loss.",
    )
    p.add_argument(
        "--insulation-window",
        type=int,
        default=d["insulation_window"],
        help="Diamond window size for the insulation profile.",
    )
    p.add_argument(
        "--grad-weight",
        type=float,
        default=d["grad_weight"],
        help="Weight for the masked Sobel gradient loss.",
    )
    p.add_argument(
        "--dist-weight",
        type=float,
        default=d["dist_weight"],
        help="Weight for distance-stratified (1/std per diagonal) L1; 0 disables.",
    )
    p.add_argument(
        "--spectral-weight",
        type=float,
        default=d["spectral_weight"],
        help="Weight for rFFT-magnitude loss on the hole crop; 0 disables.",
    )
    p.add_argument(
        "--struct-t-max-frac",
        type=float,
        default=d["struct_t_max_frac"],
        help="Apply Hi-C structure losses only for samples with t < frac * T.",
    )
    p.add_argument(
        "--d-r1-gamma",
        type=float,
        default=d["d_r1_gamma"],
        help="R1 gradient-penalty strength on real discriminator inputs; 0 disables.",
    )
    p.add_argument(
        "--d-r1-every",
        type=int,
        default=d["d_r1_every"],
        help="Apply the R1 penalty every N discriminator steps (lazy regularization).",
    )
    p.add_argument(
        "--adv-weight",
        type=float,
        default=d["adv_weight"],
        help="Weight for LSGAN generator adversarial loss on low-t x0 predictions.",
    )
    p.add_argument(
        "--adv-mse-threshold",
        type=float,
        default=d["adv_mse_threshold"],
        help="Unlock adversarial training once mean train_mse <= this value.",
    )
    p.add_argument(
        "--adv-t-max-frac",
        type=float,
        default=d["adv_t_max_frac"],
        help="Apply adversarial loss only for samples with t < frac * num_timesteps.",
    )
    p.add_argument(
        "--adaptive-adv",
        action=argparse.BooleanOptionalAction,
        default=d["adaptive_adv"],
        help="Scale adv loss by ||grad rec|| / ||grad adv|| at the decoder's last layer.",
    )
    p.add_argument(
        "--adv-lambda-max",
        type=float,
        default=d["adv_lambda_max"],
        help="Upper clamp for the adaptive adversarial scale.",
    )
    p.add_argument(
        "--fm-weight",
        type=float,
        default=d["fm_weight"],
        help="Weight for discriminator feature-matching L1 on adv-gated samples; 0 disables.",
    )
    p.add_argument(
        "--d-lr",
        type=float,
        default=d["d_lr"],
        help="Discriminator AdamW learning rate.",
    )
    p.add_argument(
        "--adv-real-label",
        type=float,
        default=d["adv_real_label"],
        help="Soft real label for discriminator LSGAN loss.",
    )
    p.add_argument(
        "--adv-fake-label",
        type=float,
        default=d["adv_fake_label"],
        help="Soft fake label for discriminator LSGAN loss.",
    )
    p.add_argument(
        "--ssim-weight",
        type=float,
        default=d["ssim_weight"],
        help="Weight for masked-region SSIM loss on low-t x0 predictions.",
    )
    p.add_argument(
        "--ssim-mse-threshold",
        type=float,
        default=d["ssim_mse_threshold"],
        help="Unlock SSIM loss once mean train_mse <= this value (MSE-only before).",
    )
    p.add_argument(
        "--ssim-t-max-frac",
        type=float,
        default=d["ssim_t_max_frac"],
        help="Apply SSIM loss only for samples with t < frac * num_timesteps.",
    )
    p.add_argument(
        "--x0-l1-weight",
        type=float,
        default=d["x0_l1_weight"],
        help="Weight for masked x0 L1 loss on low-t predictions (0 disables).",
    )
    p.add_argument(
        "--x0-l1-t-max-frac",
        type=float,
        default=d["x0_l1_t_max_frac"],
        help="Apply x0 L1 only for samples with t < frac * num_timesteps.",
    )
    p.add_argument(
        "--best-selection",
        type=str,
        default=d["best_selection"],
        choices=("balanced", "weighted"),
        help="balanced: Pareto front + maximin over history-normalized masked "
        "PSNR/SSIM/FID; weighted: legacy fixed-scale weighted sum.",
    )
    p.add_argument(
        "--best-min-step",
        type=int,
        default=d["best_min_step"],
        help="Ignore early steps below this for best selection.",
    )
    p.add_argument(
        "--best-psnr-weight",
        type=float,
        default=d["best_psnr_weight"],
        help="Weight on (psnr_masked/40) in best-model selection score.",
    )
    p.add_argument(
        "--best-ssim-weight",
        type=float,
        default=d["best_ssim_weight"],
        help="Weight on (ssim_masked/1) in best-model selection score.",
    )
    p.add_argument(
        "--best-fid-weight",
        type=float,
        default=d["best_fid_weight"],
        help="Weight on (fid_masked/350) in best-model selection score (subtracted).",
    )
    p.add_argument("--num-timesteps", type=int, default=d["num_timesteps"])
    p.add_argument(
        "--prediction",
        type=str,
        default=d["prediction"],
        choices=("x0", "eps"),
        help="Network target: direct x0 (one-step infer) or eps.",
    )
    p.add_argument(
        "--infer-t",
        type=int,
        default=d["infer_t"],
        help="Timestep for one-step infer/viz; <0 means T-1.",
    )
    p.add_argument("--image-size", type=int, default=d["image_size"])
    p.add_argument("--mask-size", type=int, default=d["mask_size"])
    p.add_argument(
        "--mask-placement",
        choices=MASK_PLACEMENTS,
        default=d["mask_placement"],
        help="Hole position: on the main diagonal, anywhere, or 50/50 per sample.",
    )
    p.add_argument(
        "--subset-fraction",
        type=float,
        default=d["subset_fraction"],
        help="Use this fraction of each split (0 < f <= 1).",
    )
    p.add_argument(
        "--filter-test-sparse",
        dest="test_max_zero_frac",
        nargs="?",
        type=float,
        const=0.5,
        default=0.5,
        metavar="MAX_ZERO_FRAC",
        help="Apply sparsity filtering to the test dataset (drop maps with zero "
        "fraction > MAX_ZERO_FRAC; default 0.5).",
    )
    p.add_argument(
        "--no-filter",
        "--no-filter-test-sparse",
        "--no-test-filter",
        dest="test_max_zero_frac",
        action="store_const",
        const=1.0,
        help="Disable sparsity filtering on the test dataset (keep all test samples).",
    )
    p.add_argument("--patch-size", type=int, default=d["patch_size"])
    p.add_argument("--hidden-size", type=int, default=d["hidden_size"])
    p.add_argument("--depth", type=int, default=d["depth"], help="Main DiTBlock count.")
    p.add_argument(
        "--structure-depth",
        type=int,
        default=d["structure_depth"],
        help="Structure DiTBlock + DiTCrossBlock count each.",
    )
    p.add_argument("--num-heads", type=int, default=d["num_heads"])
    p.add_argument("--dropout", type=float, default=d["dropout"])
    p.add_argument(
        "--ffc-blocks",
        type=int,
        default=d["ffc_blocks"],
        help="FFC blocks on mid features; 0 disables FFC.",
    )
    p.add_argument(
        "--ffc-ratio-global",
        type=float,
        default=d["ffc_ratio_global"],
        help="Fraction of stem channels through Fourier branch (0, 1).",
    )
    p.add_argument(
        "--ffc-downsample",
        type=int,
        default=d["ffc_downsample"],
        help="Run the FFC front-end at 1/N resolution (2 is 4x cheaper FFTs).",
    )
    p.add_argument(
        "--lg-blocks",
        type=int,
        default=d["lg_blocks"],
        help="Local+global attention blocks after the DiT trunk; 0 disables.",
    )
    p.add_argument("--lg-window", type=int, default=d["lg_window"])
    p.add_argument("--lg-pool", type=int, default=d["lg_pool"])
    p.add_argument("--stem-channels", type=int, default=d["stem_channels"])
    p.add_argument("--mid-channels", type=int, default=d["mid_channels"])
    p.add_argument(
        "--conv-head-blocks",
        type=int,
        default=d["conv_head_blocks"],
        help="Residual conv blocks in the output head.",
    )
    p.add_argument("--mask-attn-bias", type=float, default=d["mask_attn_bias"])
    p.add_argument("--learn-sigma", action="store_true", default=d["learn_sigma"])
    p.add_argument("--no-learn-sigma", action="store_false", dest="learn_sigma")
    p.add_argument("--num-workers", type=int, default=d["num_workers"])
    p.add_argument("--seed", type=int, default=d["seed"])
    p.add_argument("--resume", type=str, default="")
    p.add_argument(
        "--num-visualization-samples",
        type=int,
        default=d["num_visualization_samples"],
    )
    p.add_argument("--val-metrics-csv", type=str, default=d["val_metrics_csv"])
    p.add_argument("--loss-csv", type=str, default=None)
    p.add_argument("--loss-plot", type=str, default=d["loss_plot"])
    return p.parse_args(argv)


def main(argv: Optional[list[str]] = None) -> None:
    args = parse_args(argv)
    train(args)


if __name__ == "__main__":
    main()
