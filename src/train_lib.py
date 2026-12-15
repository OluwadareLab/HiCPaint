from __future__ import annotations

import argparse
import contextlib
import json
import math
import os
import shutil
import time
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.distributed as dist
import torch.nn as nn
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader, DistributedSampler, Subset
from tqdm import tqdm

from src.configs import DEFAULT_CONFIG_PATH, config_to_train_defaults, load_config
from src.data_loader.load_data import (
    MASK_PLACEMENTS,
    CustomDataset,
    ImageDataset,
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
from src.metric import (
    ValImageMetrics,
    balanced_pick,
    balanced_score,
    masked_composite_breakdown,
    masked_selection_score,
)
from src.model import DiffusionTransformer, PatchDiscriminator
from src.test_lib import group_indices_by_dataset_chromosome
from src.utils import (
    DiffusionSchedule,
    ModelEma,
    append_csv_row,
    barrier,
    build_warmup_cosine_scheduler,
    cleanup_distributed,
    compile_dit_stages,
    enable_fast_cuda,
    init_distributed,
    is_main_process,
    make_dataloader,
    plot_train_val_errors,
    prepare_batch,
    resolve_device,
    save_sample_comparison_grid,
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


_make_dataloader = make_dataloader
_prepare_batch = prepare_batch
_resolve_device = resolve_device
_enable_fast_cuda = enable_fast_cuda
_compile_dit_stages = compile_dit_stages


def build_dataloaders(
    img_dir: str,
    batch_size: int,
    eval_batch_size: Optional[int] = None,
    image_size: int = 256,
    mask_size: int = 64,
    mask_placement: str = "mixed",
    num_workers: int = 4,
    seed: int = 42,
    subset_fraction: float = 1.0,
    max_zero_frac: float = 0.5,
    test_max_zero_frac: Optional[float] = None,
    distributed: bool = False,
    rank: int = 0,
    world_size: int = 1,
    record_prefix: Optional[str] = None,
    train_records: Optional[str] = None,
    val_records: Optional[str] = None,
    test_records: Optional[str] = None,
    include_test: bool = False,
    log_path: Optional[str] = None,
    cache_dir: Optional[str] = None,
) -> Tuple[Dict[str, DataLoader], Dict[str, Optional[DistributedSampler]]]:
    """Build loaders from exclusive .train/.val/.test files (no internal split)."""
    zf = float(max_zero_frac)
    if not (0.0 <= zf <= 1.0):
        raise ValueError(f"max_zero_frac must be in [0, 1], got {zf}")
    test_zf = zf if test_max_zero_frac is None else float(test_max_zero_frac)
    if not (0.0 <= test_zf <= 1.0):
        raise ValueError(f"test_max_zero_frac must be in [0, 1], got {test_zf}")
    val_bs = int(eval_batch_size) if eval_batch_size is not None else int(batch_size)
    split_files = _resolve_split_records(
        record_prefix=record_prefix,
        train_records=train_records,
        val_records=val_records,
        test_records=test_records,
    )
    loaders: Dict[str, DataLoader] = {}
    samplers: Dict[str, Optional[DistributedSampler]] = {}
    split_specs: List[Tuple[str, bool, bool, int]] = [
        ("train", True, False, int(batch_size)),
        ("val", False, True, val_bs),
    ]
    if include_test:
        split_specs.append(("test", False, True, val_bs))
    for split, shuffle, deterministic, split_bs in split_specs:
        record_file = split_files[split]
        if not os.path.isfile(record_file):
            raise FileNotFoundError(f"Missing record file: {record_file}")
        # Different seed offset per split so subsets don't share the same indices.
        split_seed = int(seed) + {"train": 0, "val": 1, "test": 2}[split]
        split_zf = test_zf if split == "test" else zf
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
            max_zero_frac=split_zf,
            verbose=False,
            cache_dir=cache_dir,
        )
        sampler: Optional[DistributedSampler] = None
        if split == "train":
            sampler = DistributedSampler(
                dataset,
                num_replicas=world_size if distributed else 1,
                rank=rank if distributed else 0,
                shuffle=True,
                seed=seed,
            )
        loaders[split] = _make_dataloader(
            dataset=dataset,
            batch_size=split_bs,
            shuffle=shuffle and sampler is None,
            num_workers=num_workers,
            drop_last=(split == "train"),
            sampler=sampler,
        )
        samplers[split] = sampler
        if is_main_process(rank):
            elapsed = time.perf_counter() - split_t0
            n_samples = len(dataset)
            n_batches = len(loaders[split])
            write_log(
                f"  {split:<5} | {n_samples:>7,} samples ({n_batches:>5,} batches, bs={split_bs}) | "
                f"{_format_duration(elapsed):>6} | {record_file}",
                log_path,
            )
    return loaders, samplers


# _prepare_batch imported from src.utils.runtime above.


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
    x = torch.cat([image, mask, masked], dim=1)
    if x.device.type == "cuda":
        return x.contiguous(memory_format=torch.channels_last)
    return x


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
    return torch.amp.autocast(device_type=device.type, dtype=dtype)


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


def _per_sample_masked_mse(
    pred: torch.Tensor,
    target: torch.Tensor,
    mask: torch.Tensor,
) -> torch.Tensor:
    """Per-sample masked MSE in float32, shape ``(B,)``."""
    p = pred.float()
    tgt = target.float()
    m = mask.float()
    diff_sq = ((p - tgt) ** 2 * m).flatten(1).sum(dim=1)
    denom = m.flatten(1).sum(dim=1).clamp_min(1.0)
    return diff_sq / denom


def _accumulate_bucket_mse(
    bucket_sums: torch.Tensor,
    bucket_counts: torch.Tensor,
    per_sample_mse: torch.Tensor,
    t: torch.Tensor,
    num_timesteps: int,
) -> None:
    """Accumulate low/mid/high noise-level masked MSE sums and sample counts on GPU."""
    t_lo = num_timesteps // 3
    t_hi = (2 * num_timesteps) // 3
    sels = torch.stack([t < t_lo, (t >= t_lo) & (t < t_hi), t >= t_hi], dim=0)
    bucket_counts.add_(sels.sum(dim=1))
    bucket_sums.add_(sels.to(torch.float64) @ per_sample_mse.to(torch.float64))


def _buckets_to_dicts(
    bucket_sums: torch.Tensor,
    bucket_counts: torch.Tensor,
) -> Tuple[Dict[str, float], Dict[str, int]]:
    sums_l = bucket_sums.tolist()
    cnts_l = bucket_counts.tolist()
    names = ("low", "mid", "high")
    return (
        {name: float(sums_l[i]) for i, name in enumerate(names)},
        {name: int(cnts_l[i]) for i, name in enumerate(names)},
    )


def _finalize_bucket_mse(
    bucket_sums: Dict[str, float],
    bucket_counts: Dict[str, int],
    prefix: str,
) -> Dict[str, float]:
    return {
        f"{prefix}_mse_{name}": (
            bucket_sums[name] / bucket_counts[name]
            if bucket_counts[name] > 0
            else float("nan")
        )
        for name in ("low", "mid", "high")
    }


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
    """Compute base + enabled SSIM/structure reconstruction losses in float32."""
    base_pred = base_pred.float()
    base_target = base_target.float()
    pred = pred.float()
    gt = gt.float()
    mask = mask.float()

    use_ssim_active = bool(use_ssim) and cfg.ssim_weight > 0
    use_struct_active = bool(use_struct)
    use_x0_l1 = cfg.x0_l1_weight > 0
    n_t = schedule.num_timesteps
    snr_w = schedule.min_snr_weights(t, cfg.min_snr_gamma, prediction).float()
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


def _ordered_subset_indices(
    pool: Sequence[int],
    n_keep: int,
    front_indices: Sequence[int],
    seed: int,
) -> List[int]:
    """Random fixed subset of ``pool`` keeping ``front_indices`` first in order."""
    pool_list = list(pool)
    front_set = set(int(i) for i in front_indices)
    front = [int(i) for i in front_indices if int(i) in set(pool_list) or len(pool_list) == 0]
    remaining = [int(i) for i in pool_list if int(i) not in front_set]
    target = min(max(0, int(n_keep)), len(pool_list))
    need = max(0, target - len(front))
    if need > 0 and remaining:
        rng = np.random.default_rng(int(seed))
        chosen = rng.choice(len(remaining), size=min(need, len(remaining)), replace=False)
        rest = [remaining[int(j)] for j in chosen]
    else:
        rest = []
    return (front + rest)[:target]


def stratified_subset_indices(
    pool: Sequence[int],
    image_paths: Optional[Sequence[str]],
    n_keep: int,
    front_indices: Sequence[int],
    seed: int,
) -> List[int]:
    """Select ``n_keep`` indices stratified by ``(dataset, chromosome)``, keeping ``front_indices`` first."""
    pool_list = [int(i) for i in pool]
    target = min(max(0, int(n_keep)), len(pool_list))
    if target == 0:
        return []
    if not image_paths:
        return _ordered_subset_indices(pool_list, target, front_indices, seed)

    pool_set = set(pool_list)
    front_set: set[int] = set()
    front: List[int] = []
    for idx in front_indices:
        i = int(idx)
        if i in pool_set and i not in front_set:
            front.append(i)
            front_set.add(i)
    if len(front) >= target:
        return front[:target]

    groups_all = group_indices_by_dataset_chromosome(image_paths)
    groups = [
        (key, [i for i in idxs if i in pool_set and i not in front_set])
        for key, idxs in groups_all.items()
    ]
    groups = [(k, g) for k, g in groups if g]
    need = target - len(front)
    total_avail = sum(len(g) for _, g in groups)
    if total_avail <= 0:
        return front[:target]

    # Proportional quota via largest-remainder rounding, capped by group availability.
    exact = [need * (len(g) / total_avail) for _, g in groups]
    counts = [min(len(groups[k][1]), int(math.floor(q))) for k, q in enumerate(exact)]
    rem = need - sum(counts)
    if rem > 0:
        order = sorted(
            range(len(groups)),
            key=lambda k: (exact[k] - counts[k], len(groups[k][1]) - counts[k]),
            reverse=True,
        )
        while rem > 0:
            progressed = False
            for k in order:
                if counts[k] < len(groups[k][1]):
                    counts[k] += 1
                    rem -= 1
                    progressed = True
                    if rem == 0:
                        break
            if not progressed:
                break

    rest: List[int] = []
    for k, (_key, g_idxs) in enumerate(groups):
        take = counts[k]
        if take <= 0:
            continue
        rng = np.random.default_rng(int(seed) + k * 1009)
        chosen = rng.choice(len(g_idxs), size=take, replace=False)
        rest.extend(g_idxs[int(j)] for j in sorted(chosen.tolist()))
    return (front + rest)[:target]


@torch.inference_mode()
def evaluate_val_pass(
    model: nn.Module,
    one_step_loader: DataLoader,
    ddim_loader: DataLoader,
    viz_indices: Sequence[int],
    schedule: DiffusionSchedule,
    device: torch.device,
    image_metrics: ValImageMetrics,
    out_viz_path: str,
    step: int,
    prediction: str = "x0",
    infer_t: int = -1,
    loss_cfg: Optional[LossConfig] = None,
    use_ssim: bool = False,
    use_struct: bool = False,
    num_loss_timesteps: int = 1,
    num_sample_steps: int = 25,
    amp_dtype: Optional[torch.dtype] = None,
    seed: int = 42,
) -> Tuple[Dict[str, float], Dict[str, float], Dict[str, float]]:
    """Unified validation: 1-NFE loss + 1-step metrics on ``one_step_loader``,
    plus multi-step DDIM metrics on ``ddim_loader`` and title-free viz grid.
    """
    t0_all = time.perf_counter()
    model.eval()
    raw = unwrap_model(model)
    n_t = schedule.num_timesteps
    k_t = max(1, int(num_loss_timesteps))
    t_grid = (
        ((torch.arange(k_t, device=device, dtype=torch.float32) + 0.5) / k_t * n_t)
        .long()
        .clamp(0, n_t - 1)
    ).tolist()

    total_mse = 0.0
    total_loss_samples = 0
    rec_sums: Dict[str, float] = {}
    b_sums_t = torch.zeros(3, device=device, dtype=torch.float64)
    b_cnts_t = torch.zeros(3, device=device, dtype=torch.int64)
    gen_loss = torch.Generator(device=device)
    gen_1step = torch.Generator(device=device)

    image_metrics.reset()
    onestep_mse_sum = 0.0
    n_1step = 0
    n_viz = len(viz_indices)
    viz_gt: Optional[torch.Tensor] = None
    viz_masked: Optional[torch.Tensor] = None
    viz_onestep: Optional[torch.Tensor] = None

    for batch_idx, batch in enumerate(
        tqdm(one_step_loader, desc="Val (loss + 1-step)", leave=False)
    ):
        hole_bboxes = (
            extract_hole_bboxes(batch["mask"]) if loss_cfg is not None else None
        )
        gt, mask, masked, structure = _prepare_batch(batch, device)
        gt = gt.float()
        mask = mask.float()
        masked = masked.float()
        b = gt.shape[0]
        y = torch.zeros(b, dtype=torch.long, device=device)

        for t_val in t_grid:
            gen_loss.manual_seed(int(seed) + batch_idx * 1009 + int(t_val))
            noise = torch.randn(
                gt.shape, device=device, dtype=gt.dtype, generator=gen_loss
            )
            t = torch.full((b,), int(t_val), device=device, dtype=torch.long)
            x_t, noise = schedule.blind_q_sample(gt, mask, masked, t, noise=noise)
            with _autocast(device, amp_dtype):
                out = raw(_model_input(x_t, mask, masked), t, y, structure=structure)
            out = out.float()
            if prediction == "x0":
                x0_pred = _pred_channels(out)
                base_pred, base_target = x0_pred, gt
            else:
                eps = _pred_channels(out)
                base_pred, base_target = eps, noise
                x0_pred = schedule.predict_x0_from_eps(x_t, t, eps)

            per_sample = _per_sample_masked_mse(base_pred, base_target, mask)
            _accumulate_bucket_mse(b_sums_t, b_cnts_t, per_sample, t, n_t)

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
            total_mse += loss_val * b
            total_loss_samples += b

        gen_1step.manual_seed(int(seed) + 1 + batch_idx * 1009)
        with _autocast(device, amp_dtype):
            pred_1step = schedule.inpaint_onestep(
                raw,
                mask,
                masked,
                y=y,
                t_value=infer_t,
                prediction=prediction,
                structure=structure,
                generator=gen_1step,
            ).float()
        image_metrics.update(pred_1step, gt, mask)
        onestep_mse_sum += float(masked_mse_loss(pred_1step, gt, mask).item()) * b
        n_1step += b
        if batch_idx == 0 and n_viz > 0:
            take = min(n_viz, b)
            viz_gt = gt[:take].detach().cpu()
            viz_masked = masked[:take].detach().cpu()
            viz_onestep = pred_1step[:take].detach().cpu()

    onestep_raw = image_metrics.compute()
    onestep_metrics: Dict[str, float] = {
        f"onestep_{k}": float(v) for k, v in onestep_raw.items()
    }
    onestep_metrics["val_sample_mse_1step"] = onestep_mse_sum / max(1, n_1step)
    onestep_metrics["n_1step_samples"] = float(n_1step)

    t0_ddim = time.perf_counter()
    image_metrics.reset()
    ddim_mse_sum = 0.0
    n_ddim = 0
    gen_ddim = torch.Generator(device=device)
    viz_ddim: Optional[torch.Tensor] = None

    for batch_idx, batch in enumerate(
        tqdm(ddim_loader, desc=f"Val (DDIM-{num_sample_steps})", leave=False)
    ):
        gt, mask, masked, structure = _prepare_batch(batch, device)
        gt = gt.float()
        mask = mask.float()
        masked = masked.float()
        b = gt.shape[0]
        y = torch.zeros(b, dtype=torch.long, device=device)
        gen_ddim.manual_seed(int(seed) + batch_idx * 1009)
        with _autocast(device, amp_dtype):
            pred_ddim = schedule.inpaint(
                raw,
                mask,
                masked,
                y=y,
                num_steps=int(num_sample_steps),
                eta=0.0,
                prediction=prediction,
                structure=structure,
                generator=gen_ddim,
            ).float()
        image_metrics.update(pred_ddim, gt, mask)
        ddim_mse_sum += float(masked_mse_loss(pred_ddim, gt, mask).item()) * b
        n_ddim += b
        if batch_idx == 0 and n_viz > 0:
            take = min(n_viz, b)
            viz_ddim = pred_ddim[:take].detach().cpu()

    ddim_metrics: Dict[str, float] = dict(image_metrics.compute())
    ddim_metrics["val_sample_mse_ddim"] = ddim_mse_sum / max(1, n_ddim)
    ddim_metrics["n_ddim_samples"] = float(n_ddim)
    ddim_time = time.perf_counter() - t0_ddim
    ddim_metrics["ddim_time"] = ddim_time

    if viz_gt is not None and viz_masked is not None and viz_ddim is not None:
        save_sample_comparison_grid(
            gt=viz_gt,
            masked=viz_masked,
            pred_ddim=viz_ddim,
            pred_onestep=viz_onestep,
            indices=viz_indices,
            out_path=out_viz_path,
            step=step,
            ddim_steps=int(num_sample_steps),
            max_rows=len(viz_indices),
            show_titles=False,
        )

    total_eval_time = time.perf_counter() - t0_all
    onestep_metrics["onestep_time"] = total_eval_time - ddim_time
    bucket_sums, bucket_counts = _buckets_to_dicts(b_sums_t, b_cnts_t)
    denom = max(1, total_loss_samples)
    loss_metrics: Dict[str, float] = {
        "val_loss": total_mse / denom,
        "val_mse": total_mse / denom,
    }
    for k, s in rec_sums.items():
        loss_metrics[f"val_{k}"] = s / denom
    loss_metrics["val_total_loss"] = loss_metrics.get("val_rec", loss_metrics["val_mse"])
    loss_metrics.update(_finalize_bucket_mse(bucket_sums, bucket_counts, "val"))
    loss_metrics["val_loss_time"] = total_eval_time
    loss_metrics["n_val_loss"] = float(n_1step)
    return loss_metrics, ddim_metrics, onestep_metrics


@torch.inference_mode()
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
    amp_dtype: Optional[torch.dtype] = None,
) -> Dict[str, float]:
    """Full-split evaluation (reserved for optional post-training eval)."""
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
        gt = gt.float()
        mask = mask.float()
        masked = masked.float()
        b = gt.shape[0]
        # Deterministic low-discrepancy t (golden-ratio stride) for epoch-comparable val_loss.
        n_t = schedule.num_timesteps
        stride = max(1, round(0.6180339887 * n_t))
        while math.gcd(stride, n_t) != 1:
            stride += 1
        t = ((torch.arange(b, device=device) + count) * stride) % n_t
        x_t, noise = schedule.blind_q_sample(gt, mask, masked, t)
        y = torch.zeros(b, dtype=torch.long, device=device)
        with _autocast(device, amp_dtype):
            out = raw(_model_input(x_t, mask, masked), t, y, structure=structure)
        out = out.float()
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
            with _autocast(device, amp_dtype):
                pred = schedule.inpaint_onestep(
                    raw,
                    mask,
                    masked,
                    y=y,
                    t_value=infer_t,
                    prediction=prediction,
                    structure=structure,
                ).float()
            image_metrics.update(pred, gt, mask)
            total_infer += float(masked_mse_loss(pred, gt, mask).item()) * b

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


def _format_loss_components(
    metrics: Dict[str, float],
    prefix: str,
    loss_cfg: LossConfig,
    used_ssim: bool,
    used_struct: bool,
    used_adv: bool = False,
) -> str:
    """Format individual and combined losses plus noise-bucket MSEs cleanly."""
    total_key = f"{prefix}_loss" if prefix == "train" else f"{prefix}_total_loss"
    parts = [
        f"total={metrics.get(total_key, float('nan')):.4f}",
        f"mse={metrics.get(f'{prefix}_mse', float('nan')):.4f}",
        f"base={metrics.get(f'{prefix}_base', float('nan')):.4f}",
    ]
    if loss_cfg.x0_l1_weight > 0:
        parts.append(f"x0_l1={metrics.get(f'{prefix}_x0_l1', float('nan')):.4f}")
    if used_ssim and loss_cfg.ssim_weight > 0:
        parts.append(f"ssim={metrics.get(f'{prefix}_ssim', float('nan')):.4f}")
    if used_struct:
        for label, key, weight in (
            ("strat", f"{prefix}_strat", loss_cfg.strat_weight),
            ("insul", f"{prefix}_insul", loss_cfg.insulation_weight),
            ("grad", f"{prefix}_grad", loss_cfg.grad_weight),
            ("dist", f"{prefix}_dist", loss_cfg.dist_weight),
            ("spec", f"{prefix}_spec", loss_cfg.spectral_weight),
        ):
            if weight > 0:
                parts.append(f"{label}={metrics.get(key, float('nan')):.4f}")
    parts.append(f"rec={metrics.get(f'{prefix}_rec', float('nan')):.4f}")
    if used_adv and loss_cfg.adv_weight > 0:
        adv_g = metrics.get(f"{prefix}_adv_g", float("nan"))
        parts.append(f"adv_g={adv_g:.4f}")
        if loss_cfg.fm_weight > 0:
            parts.append(f"fm={metrics.get(f'{prefix}_fm', float('nan')):.4f}")
        parts.append(f"adv_d={metrics.get(f'{prefix}_adv_d', float('nan')):.4f}")
    parts.append(
        f"mse[lo,mid,hi]=["
        f"{metrics.get(f'{prefix}_mse_low', float('nan')):.4f}, "
        f"{metrics.get(f'{prefix}_mse_mid', float('nan')):.4f}, "
        f"{metrics.get(f'{prefix}_mse_high', float('nan')):.4f}]"
    )
    return " | ".join(parts)


def _format_train_metrics(
    metrics: Dict[str, float],
    loss_cfg: LossConfig,
    used_ssim: bool,
    used_struct: bool,
    used_adv: bool,
) -> str:
    return _format_loss_components(
        metrics,
        prefix="train",
        loss_cfg=loss_cfg,
        used_ssim=used_ssim,
        used_struct=used_struct,
        used_adv=used_adv,
    )


def _format_val_loss_metrics(
    metrics: Dict[str, float],
    loss_cfg: LossConfig,
    used_ssim: bool,
    used_struct: bool,
) -> str:
    return _format_loss_components(
        metrics,
        prefix="val",
        loss_cfg=loss_cfg,
        used_ssim=used_ssim,
        used_struct=used_struct,
        used_adv=False,
    )


def _make_adamw(
    params: List[Dict[str, Any]],
    lr: float,
    device: torch.device,
) -> torch.optim.Optimizer:
    """Create AdamW with fused CUDA kernels when supported."""
    kwargs: Dict[str, Any] = {"lr": lr, "betas": (0.9, 0.95)}
    if device.type == "cuda":
        try:
            return torch.optim.AdamW(params, fused=True, **kwargs)
        except (TypeError, RuntimeError):
            pass
    return torch.optim.AdamW(params, **kwargs)


def _infinite_batches(
    loader: DataLoader,
    sampler: Optional[DistributedSampler] = None,
    start_epoch: int = 0,
    start_batch: int = 0,
):
    """Yield ``(batch, next_cursor)`` forever, skipping batches already consumed."""
    epoch = int(start_epoch)
    batch_offset = int(start_batch)
    if batch_offset < 0:
        raise ValueError(f"start_batch must be >= 0, got {batch_offset}")
    while True:
        if sampler is not None:
            sampler.set_epoch(epoch)
        if hasattr(loader.dataset, "set_epoch"):
            loader.dataset.set_epoch(epoch)
        n_batches = len(loader)
        if n_batches <= 0:
            raise ValueError("Cannot iterate an empty training DataLoader")
        if batch_offset >= n_batches:
            epoch += batch_offset // n_batches
            batch_offset %= n_batches
            if sampler is not None:
                sampler.set_epoch(epoch)
            if hasattr(loader.dataset, "set_epoch"):
                loader.dataset.set_epoch(epoch)
        for batch_idx, batch in enumerate(loader):
            if batch_idx < batch_offset:
                continue
            next_cursor = (
                (epoch, batch_idx + 1)
                if batch_idx + 1 < n_batches
                else (epoch + 1, 0)
            )
            yield batch, next_cursor
        epoch += 1
        batch_offset = 0


def _resume_data_cursor(
    checkpoint: Dict[str, Any], batches_per_epoch: int
) -> Tuple[int, int]:
    """Return saved epoch/batch position, or legacy epoch-only approximation."""
    data_epoch = checkpoint.get("data_epoch")
    batch_offset = checkpoint.get("data_batch_offset")
    if data_epoch is not None or batch_offset is not None:
        if data_epoch is None or batch_offset is None:
            raise ValueError("Checkpoint has incomplete training data cursor")
        cursor = int(data_epoch), int(batch_offset)
        if cursor[0] < 0 or cursor[1] < 0:
            raise ValueError(f"Checkpoint has invalid training data cursor: {cursor}")
        return cursor
    global_step = max(0, int(checkpoint.get("global_step", 0)))
    return global_step // max(1, int(batches_per_epoch)), 0


def _all_reduce_bool(ok: bool, device: torch.device, world_size: int) -> bool:
    """Return True iff every DDP rank reports ``ok``."""
    if int(world_size) > 1 and dist.is_initialized():
        flag = torch.tensor([1 if ok else 0], device=device, dtype=torch.int32)
        dist.all_reduce(flag, op=dist.ReduceOp.MIN)
        return bool(flag.item())
    return ok


def _merge_train_window(
    acc: Optional[Dict[str, Any]],
    chunk: Dict[str, float],
    steps: int,
    bucket_sums: Dict[str, float],
    bucket_counts: Dict[str, int],
) -> Dict[str, Any]:
    """Merge a ``train_steps`` chunk into the active ``val_loss_every`` window."""
    if acc is None:
        acc = {
            "steps": 0,
            "weighted": {},
            "time": 0.0,
            "samples": 0.0,
            "bucket_sums": {"low": 0.0, "mid": 0.0, "high": 0.0},
            "bucket_counts": {"low": 0, "mid": 0, "high": 0},
        }
    w = max(1, int(steps))
    acc["steps"] += w
    acc["time"] += float(chunk.get("train_time", 0.0))
    acc["samples"] += float(chunk.get("samples_per_sec", 0.0)) * float(
        chunk.get("train_time", 0.0)
    )
    for k, v in chunk.items():
        if k in ("samples_per_sec", "train_time", "train_steps_done", "skipped_steps"):
            continue
        if k.startswith("train_mse_") and k.split("_")[-1] in ("low", "mid", "high"):
            continue
        acc["weighted"][k] = acc["weighted"].get(k, 0.0) + float(v) * w
    for name in ("low", "mid", "high"):
        acc["bucket_sums"][name] += bucket_sums[name]
        acc["bucket_counts"][name] += bucket_counts[name]
    return acc


def _finalize_train_window(acc: Dict[str, Any]) -> Dict[str, float]:
    denom = max(1, int(acc["steps"]))
    out = {k: v / denom for k, v in acc["weighted"].items()}
    out.update(_finalize_bucket_mse(acc["bucket_sums"], acc["bucket_counts"], "train"))
    elapsed = max(1e-6, float(acc["time"]))
    out["train_time"] = elapsed
    out["samples_per_sec"] = float(acc["samples"]) / elapsed
    return out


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
    world_size: int = 1,
    grad_accum_steps: int = 1,
    scaler: Any = None,
    max_consecutive_skips: int = 50,
) -> Tuple[
    Dict[str, float],
    int,
    Dict[str, float],
    Dict[str, int],
    Optional[Tuple[int, int]],
]:
    """Run ``num_steps`` effective optimizer updates from a cycling batch iterator."""
    model.train()
    disc.train()

    cfg = loss_cfg
    grad_accum = max(1, int(grad_accum_steps))
    use_adv = bool(use_adv) and cfg.adv_weight > 0
    use_ssim = bool(use_ssim) and cfg.ssim_weight > 0
    use_struct = bool(use_struct)
    n_t = schedule.num_timesteps
    t_max_adv = int(cfg.adv_t_max_frac * n_t)
    total_target = int(max_steps) if max_steps is not None else None
    max_norm = float(grad_clip) if float(grad_clip) > 0 else float("inf")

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
            "fm",
            "adv_d",
            "total",
            "grad_norm",
        )
    }
    b_sums_t = torch.zeros(3, device=device, dtype=torch.float64)
    b_cnts_t = torch.zeros(3, device=device, dtype=torch.int64)
    n_batches = 0
    skipped_steps = 0
    consecutive_skips = 0
    steps_done = 0
    total_samples = 0
    next_cursor: Optional[Tuple[int, int]] = None
    end_step = global_step + max(0, int(num_steps))

    pbar = tqdm(
        total=max(0, int(num_steps)),
        desc=f"steps {global_step + 1}-{end_step}",
        leave=False,
    )
    loop_t0 = time.perf_counter()

    while steps_done < int(num_steps):
        optimizer_g.zero_grad(set_to_none=True)
        g_loss_finite = torch.ones((), device=device, dtype=torch.bool)
        micro_done = 0
        exhausted = False
        step_loss_acc: Dict[str, torch.Tensor] = {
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
                "fm",
                "total",
            )
        }
        step_mse_samples: List[Tuple[torch.Tensor, torch.Tensor]] = []
        adv_cache: List[
            Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, Optional[torch.Tensor]]
        ] = []

        for micro_idx in range(grad_accum):
            try:
                batch, next_cursor = next(batch_iter)
            except StopIteration:
                exhausted = True
                break
            micro_done += 1
            hole_bboxes = extract_hole_bboxes(batch["mask"])
            gt, mask, masked, structure = _prepare_batch(batch, device)
            gt = gt.float()
            mask = mask.float()
            masked = masked.float()
            b = gt.shape[0]
            total_samples += b * max(1, int(world_size))
            t = schedule.sample_timesteps(b, device, high_t_bias=cfg.high_t_bias)
            x_t, noise = schedule.blind_q_sample(gt, mask, masked, t)
            if prediction == "x0":
                x_t, t = schedule.apply_zero_hole(x_t, t, mask, masked, cfg.zero_hole_prob)
            x_t = x_t.float()
            noise = noise.float()
            y = torch.zeros(b, dtype=torch.long, device=device)
            adv_w = (t <= t_max_adv).float() if use_adv else None

            sync_ctx = (
                model.no_sync()
                if (hasattr(model, "no_sync") and micro_idx < grad_accum - 1)
                else contextlib.nullcontext()
            )
            with sync_ctx:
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
                pred = _compose(mask, masked, x0_pred).float()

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
                raw_d = unwrap_model(disc)
                if use_adv:
                    # Skip computing unused disc parameter gradients during G's backward.
                    for p in raw_d.parameters():
                        p.requires_grad_(False)
                    if cfg.fm_weight > 0:
                        fake_logits, fake_feats = raw_d(
                            _disc_input(pred, mask, masked), return_feats=True
                        )
                        with torch.no_grad():
                            _, real_feats = raw_d(
                                _disc_input(gt, mask, masked), return_feats=True
                            )
                        loss_fm = feature_matching_loss(
                            [f.float() for f in fake_feats],
                            [r.float() for r in real_feats],
                            sample_weight=adv_w,
                        )
                    else:
                        fake_logits = raw_d(_disc_input(pred, mask, masked))
                    loss_adv_g = adv_loss.g_loss(fake_logits.float(), sample_weight=adv_w)
                else:
                    loss_adv_g = zero

                loss_g = loss_rec + cfg.adv_weight * loss_adv_g + cfg.fm_weight * loss_fm
                try:
                    g_loss_finite = g_loss_finite & torch.isfinite(loss_g.detach())
                    scaled_loss_g = loss_g / float(grad_accum)
                    if scaler is not None:
                        scaler.scale(scaled_loss_g).backward()
                    else:
                        scaled_loss_g.backward()
                finally:
                    if use_adv:
                        for p in raw_d.parameters():
                            p.requires_grad_(True)

            with torch.no_grad():
                per_sample = _per_sample_masked_mse(
                    base_pred.detach(), base_target.detach(), mask
                )
                step_mse_samples.append((per_sample, t))
                micro_losses = {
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
                    "fm": loss_fm,
                    "total": loss_g,
                }
                for key, value in micro_losses.items():
                    step_loss_acc[key] += value.detach().to(torch.float64)
                if use_adv:
                    adv_cache.append(
                        (
                            gt.detach(),
                            mask.detach(),
                            masked.detach(),
                            pred.detach(),
                            adv_w.detach() if adv_w is not None else None,
                        )
                    )

        if exhausted and micro_done == 0:
            optimizer_g.zero_grad(set_to_none=True)
            break
        if exhausted and micro_done < grad_accum:
            optimizer_g.zero_grad(set_to_none=True)
            break

        if scaler is not None:
            scaler.unscale_(optimizer_g)
        grad_norm_t = nn.utils.clip_grad_norm_(model.parameters(), max_norm)
        g_ok = _all_reduce_bool(
            bool((g_loss_finite & torch.isfinite(grad_norm_t)).item()),
            device,
            world_size,
        )

        if not g_ok:
            optimizer_g.zero_grad(set_to_none=True)
            if scaler is not None:
                scaler.update()
            if use_adv:
                optimizer_d.zero_grad(set_to_none=True)
            skipped_steps += 1
            consecutive_skips += 1
            if consecutive_skips >= int(max_consecutive_skips):
                raise RuntimeError(
                    f"Aborting training after {consecutive_skips} consecutive non-finite steps."
                )
            continue

        if scaler is not None:
            scaler.step(optimizer_g)
            scaler.update()
        else:
            optimizer_g.step()
        optimizer_g.zero_grad(set_to_none=True)

        zero = torch.zeros((), device=device)
        loss_d = zero
        if (
            use_adv
            and adv_cache
            and bool(torch.stack([torch.isfinite(item[3]).all() for item in adv_cache]).all().item())
        ):
            optimizer_d.zero_grad(set_to_none=True)
            do_r1 = cfg.d_r1_gamma > 0 and (global_step % max(1, cfg.d_r1_every) == 0)
            d_loss_acc = torch.zeros((), device=device, dtype=torch.float64)
            d_loss_finite = torch.ones((), device=device, dtype=torch.bool)
            for d_idx, (c_gt, c_mask, c_masked, c_pred, c_adv_w) in enumerate(adv_cache):
                d_sync_ctx = (
                    disc.no_sync()
                    if (hasattr(disc, "no_sync") and d_idx < len(adv_cache) - 1)
                    else contextlib.nullcontext()
                )
                real_in = _disc_input(c_gt, c_mask, c_masked)
                fake_in = _disc_input(c_pred, c_mask, c_masked)
                if do_r1:
                    real_in = real_in.detach().requires_grad_(True)
                with d_sync_ctx:
                    real_logits, fake_logits = disc(
                        torch.cat([real_in, fake_in], dim=0)
                    ).chunk(2, dim=0)
                    loss_d_micro = adv_loss.d_loss(
                        real_logits.float(), fake_logits.float(), sample_weight=c_adv_w
                    )
                    if do_r1:
                        loss_d_micro = loss_d_micro + 0.5 * cfg.d_r1_gamma * r1_penalty(
                            real_logits.float(), real_in
                        )
                    d_loss_finite = d_loss_finite & torch.isfinite(loss_d_micro.detach())
                    (loss_d_micro / float(len(adv_cache))).backward()
                    d_loss_acc += loss_d_micro.detach().to(torch.float64)
            grad_norm_d = nn.utils.clip_grad_norm_(disc.parameters(), max_norm)
            if _all_reduce_bool(
                bool((d_loss_finite & torch.isfinite(grad_norm_d)).item()),
                device,
                world_size,
            ):
                optimizer_d.step()
                loss_d = (d_loss_acc / float(len(adv_cache))).to(dtype=torch.float32)
            else:
                optimizer_d.zero_grad(set_to_none=True)
            optimizer_d.zero_grad(set_to_none=True)
        elif use_adv:
            optimizer_d.zero_grad(set_to_none=True)

        global_step += 1
        steps_done += 1
        consecutive_skips = 0
        if ema is not None:
            ema.update(model, step=global_step)
        scheduler.step()

        with torch.no_grad():
            for per_sample, t_micro in step_mse_samples:
                _accumulate_bucket_mse(b_sums_t, b_cnts_t, per_sample, t_micro, n_t)
        inv_accum = 1.0 / float(max(1, micro_done))
        for key, value in step_loss_acc.items():
            sums[key] += value * inv_accum
        sums["adv_d"] += loss_d.detach().to(torch.float64)
        sums["grad_norm"] += grad_norm_t.detach().to(torch.float64)
        n_batches += 1

        pbar.update(1)
        if log_every > 0 and (
            global_step % log_every == 0 or steps_done == int(num_steps)
        ):
            step_total_val = float(step_loss_acc["total"].item()) * inv_accum
            step_mse_val = float(step_loss_acc["mse"].item()) * inv_accum
            postfix = {
                "step": f"{global_step}"
                + (f"/{total_target}" if total_target else ""),
                "loss": f"{step_total_val:.4f}",
                "mse": f"{step_mse_val:.4f}",
                "gnorm": f"{float(grad_norm_t.item()):.2f}",
                "lr": f"{optimizer_g.param_groups[0]['lr']:.2e}",
            }
            if use_ssim:
                postfix["ssim"] = f"{float(step_loss_acc['ssim'].item()) * inv_accum:.4f}"
            if use_struct and cfg.strat_weight > 0:
                postfix["strat"] = f"{float(step_loss_acc['strat'].item()) * inv_accum:.4f}"
            if use_adv:
                postfix["adv_g"] = f"{float(step_loss_acc['adv_g'].item()) * inv_accum:.4f}"
            pbar.set_postfix(postfix)

    pbar.close()
    optimizer_g.zero_grad(set_to_none=True)
    optimizer_d.zero_grad(set_to_none=True)
    train_elapsed = max(1e-6, time.perf_counter() - loop_t0)
    denom = max(1, n_batches)
    metrics = {f"train_{k}": float(v.item()) / denom for k, v in sums.items()}
    metrics["train_loss"] = metrics.pop("train_total")
    metrics["grad_norm"] = metrics.pop("train_grad_norm")
    bucket_sums, bucket_counts = _buckets_to_dicts(b_sums_t, b_cnts_t)
    metrics.update(_finalize_bucket_mse(bucket_sums, bucket_counts, "train"))
    metrics["train_time"] = train_elapsed
    metrics["samples_per_sec"] = float(total_samples) / train_elapsed
    metrics["train_steps_done"] = float(steps_done)
    metrics["skipped_steps"] = float(skipped_steps)
    return metrics, global_step, bucket_sums, bucket_counts, next_cursor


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
    best_val_loss: Optional[float] = None,
    best_early_stop_score: Optional[float] = None,
    evals_no_improve: int = 0,
    hist_steps: Optional[List[int]] = None,
    hist_errors: Optional[Dict[str, Tuple[List[float], List[float]]]] = None,
    data_cursor: Optional[Tuple[int, int]] = None,
) -> None:
    """Save full resumable training checkpoint (unwraps DDP)."""
    parent = os.path.dirname(path)
    if parent:
        os.makedirs(parent, exist_ok=True)
    ema_state = ema.state_dict() if ema is not None else None
    torch.save(
        {
            "epoch": epoch,
            "best_score": best_score,
            "best_val": best_score,  # alias for older resume paths
            "best_val_loss": (
                float(best_val_loss) if best_val_loss is not None else float("inf")
            ),
            "best_early_stop_score": (
                float(best_early_stop_score)
                if best_early_stop_score is not None
                else float("-inf")
            ),
            "evals_no_improve": int(evals_no_improve),
            "hist_steps": list(hist_steps or []),
            "hist_errors": {
                k: (list(tr), list(va))
                for k, (tr, va) in (hist_errors or {}).items()
            },
            "adv_unlocked": bool(adv_unlocked),
            "ssim_unlocked": bool(ssim_unlocked),
            "struct_unlocked": bool(struct_unlocked),
            "global_step": int(global_step),
            "data_epoch": int(data_cursor[0]) if data_cursor is not None else None,
            "data_batch_offset": int(data_cursor[1]) if data_cursor is not None else None,
            "sel_history": list(sel_history or []),
            "best_epoch": best_epoch,  # legacy alias (= best_step)
            "best_step": best_epoch,
            "ema_model": ema_state,
            "ema_updates": int(ema.num_updates) if ema is not None else 0,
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
    """Save best DiT weights (criteria: masked HiCRep/SSIM/FID/PSNR selection score).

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
            "hicrep_masked": float(m.get("hicrep_masked", float("nan"))),
            "psnr_masked": float(m.get("psnr_masked", float("nan"))),
            "ssim_masked": float(m.get("ssim_masked", float("nan"))),
            "fid_masked": float(m.get("fid_masked", float("nan"))),
            "model": unwrap_model(model).state_dict(),
        },
        path,
    )


def _has_nonfinite_val_metrics(
    val_loss_metrics: Dict[str, float],
    ddim_metrics: Dict[str, float],
    sel_score: float,
    n_ddim: int,
) -> bool:
    """Return True if validation produced any NaN/Inf metric (divergence guard)."""
    if not math.isfinite(sel_score):
        return True
    for key in ("val_loss", "val_mse", "val_total_loss"):
        if key in val_loss_metrics and not math.isfinite(float(val_loss_metrics[key])):
            return True
    for key in ("hicrep_masked", "ssim_masked", "psnr_masked"):
        if not math.isfinite(float(ddim_metrics.get(key, float("nan")))):
            return True
    if int(n_ddim) >= 2 and not math.isfinite(
        float(ddim_metrics.get("fid_masked", float("nan")))
    ):
        return True
    return False


def _update_early_stopping(
    sel_score: float,
    best_early_stop_score: float,
    evals_no_improve: int,
    *,
    global_step: int,
    min_step: int,
    min_delta: float,
) -> Tuple[float, int, bool]:
    """Update tolerance-aware composite-score early-stopping state.

    Returns ``(best_early_stop_score, evals_no_improve, diverged)``.
    Stalls before ``min_step`` do not increment ``evals_no_improve``.
    """
    if not math.isfinite(sel_score):
        return best_early_stop_score, evals_no_improve, True
    delta = float(min_delta)
    improved = (
        not math.isfinite(best_early_stop_score)
        or (sel_score >= best_early_stop_score + delta if delta > 0.0 else sel_score > best_early_stop_score)
    )
    if int(global_step) < int(min_step):
        if improved:
            return float(sel_score), 0, False
        return best_early_stop_score, 0, False
    if improved:
        return float(sel_score), 0, False
    return best_early_stop_score, evals_no_improve + 1, False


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
        device = _resolve_device(args.device)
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
    candidates_dir = os.path.join(args.checkpoint_dir, "candidates")
    grid_dir = os.path.join(args.checkpoint_dir, "grid")
    best_selection = str(args.best_selection).strip().lower()
    if best_selection not in ("optimal", "composite", "balanced", "weighted"):
        raise ValueError(
            f"best_selection must be 'optimal', 'composite', 'weighted', or 'balanced', got {best_selection!r}"
        )
    grad_accum_steps = max(1, int(getattr(args, "grad_accum_steps", 1)))
    eff_batch_size = int(args.batch_size) * grad_accum_steps * max(1, int(world_size))
    ddim_csv = (
        args.val_metrics_csv
        if isinstance(args.val_metrics_csv, str) and args.val_metrics_csv
        else os.path.join(args.output_dir, "val_metrics_ddim.csv")
    )
    onestep_csv = os.path.join(
        os.path.dirname(ddim_csv) or args.output_dir, "val_metrics_1step.csv"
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

    best_val_loss_path = os.path.join(args.checkpoint_dir, "best_val_loss.pt")
    best_viz_path = os.path.join(viz_dir, "best_model.png")
    ddim_fields = [
        "step",
        "eval_type",
        "hicrep",
        "ssim",
        "psnr",
        "fid",
        "sel_score",
        "hicrep_norm",
        "ssim_norm",
        "psnr_norm",
        "fid_norm",
        "hicrep_contrib",
        "ssim_contrib",
        "psnr_contrib",
        "fid_contrib",
    ]
    onestep_fields = [
        "step",
        "eval_type",
        "hicrep",
        "ssim",
        "fid",
        "psnr",
    ]
    loss_fields = [
        "step",
        "eval_type",
        "train_total_loss",
        "val_total_loss",
        "train_mse",
        "val_mse",
    ]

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
        sparse_part = (
            f" | max_zero_frac={float(args.max_zero_frac):g}"
            if float(args.max_zero_frac) < 1.0
            else " | sparse=all"
        )
        test_sparse_part = (
            f" | test_max_zero_frac={float(args.test_max_zero_frac):g}"
            if float(args.test_max_zero_frac) < 1.0
            else " | test_sparse=all"
        )
        write_log(
            f"Data  | dir={args.img_dir} | img={args.image_size}px "
            f"mask={args.mask_size} ({args.mask_placement}) | "
            f"batch_size={args.batch_size} grad_accum={grad_accum_steps} "
            f"eff_batch_size={eff_batch_size} eval_batch_size={args.eval_batch_size} | "
            f"workers={args.num_workers} | "
            f"seed={args.seed}{subset_part}{sparse_part}{test_sparse_part}",
            log_path,
        )

    resolved_cache_dir: Optional[str] = None
    if bool(getattr(args, "cache_features", True)):
        resolved_cache_dir = str(getattr(args, "cache_dir", "") or "").strip() or (
            os.path.join(args.img_dir, ".hicpaint_cache") if args.img_dir else None
        )
    loaders, samplers = build_dataloaders(
        img_dir=args.img_dir,
        batch_size=args.batch_size,
        eval_batch_size=args.eval_batch_size,
        image_size=args.image_size,
        mask_size=args.mask_size,
        mask_placement=args.mask_placement,
        num_workers=args.num_workers,
        seed=args.seed,
        subset_fraction=float(args.subset_fraction),
        max_zero_frac=float(args.max_zero_frac),
        test_max_zero_frac=float(args.test_max_zero_frac),
        distributed=distributed,
        rank=rank,
        world_size=world_size,
        record_prefix=args.record_prefix,
        train_records=args.train_records,
        val_records=args.val_records,
        test_records=args.test_records,
        include_test=bool(args.run_final_eval),
        log_path=log_path if main else None,
        cache_dir=resolved_cache_dir,
    )
    val_dataset = loaders["val"].dataset
    n_val = len(val_dataset)
    val_paths = getattr(val_dataset, "image_paths", None)
    val_sample_every_cfg = max(0, int(args.val_sample_every))

    n_viz = max(0, min(int(args.num_visualization_samples), n_val))
    viz_indices = stratified_subset_indices(
        range(n_val), val_paths, n_viz, [], seed=int(args.seed) + 31
    )
    bench_frac = float(getattr(args, "val_bench_fraction", 0.25))
    bench_count = max(1, min(n_val, int(round(n_val * bench_frac)))) if n_val > 0 else 0
    bench_1step_indices = stratified_subset_indices(
        range(n_val), val_paths, bench_count, viz_indices, seed=int(args.seed) + 17
    )
    quick_pool = range(n_val) if val_sample_every_cfg <= 0 else bench_1step_indices
    quick_1step_indices = stratified_subset_indices(
        quick_pool,
        val_paths,
        min(int(args.val_loss_samples), len(quick_pool)),
        viz_indices,
        seed=int(args.seed) + 19,
    )
    ddim_quick_indices = quick_1step_indices[
        : min(int(args.val_sample_count), len(quick_1step_indices))
    ]
    ddim_bench_indices = bench_1step_indices[
        : min(int(getattr(args, "val_bench_ddim_samples", 1000)), len(bench_1step_indices))
    ]
    if main and n_val > 0:
        proxy_meta = {
            "n_val": int(n_val),
            "seed": int(args.seed),
            "proxy_indices": [int(i) for i in ddim_quick_indices],
            "quick_1step_indices": [int(i) for i in quick_1step_indices],
            "viz_indices": [int(i) for i in viz_indices],
        }
        with open(os.path.join(args.output_dir, "val_proxy_indices.json"), "w", encoding="utf-8") as f:
            json.dump(proxy_meta, f, indent=2)

    eval_workers = min(int(args.num_workers), 4)
    eval_bs = int(args.eval_batch_size)
    quick_1step_loader = _make_dataloader(
        dataset=Subset(val_dataset, quick_1step_indices),
        batch_size=min(eval_bs, max(1, len(quick_1step_indices))),
        shuffle=False,
        num_workers=eval_workers,
        drop_last=False,
    )
    ddim_quick_loader = _make_dataloader(
        dataset=Subset(val_dataset, ddim_quick_indices),
        batch_size=min(eval_bs, max(1, len(ddim_quick_indices))),
        shuffle=False,
        num_workers=eval_workers,
        drop_last=False,
    )
    bench_1step_loader = _make_dataloader(
        dataset=Subset(val_dataset, bench_1step_indices),
        batch_size=min(eval_bs, max(1, len(bench_1step_indices))),
        shuffle=False,
        num_workers=eval_workers,
        drop_last=False,
    )
    ddim_bench_loader = _make_dataloader(
        dataset=Subset(val_dataset, ddim_bench_indices),
        batch_size=min(eval_bs, max(1, len(ddim_bench_indices))),
        shuffle=False,
        num_workers=eval_workers,
        drop_last=False,
    )
    if main and n_val > 0:
        bench_desc = (
            f" | Bench (every {val_sample_every_cfg:,} steps): "
            f"{len(bench_1step_indices):,} ({bench_frac * 100:.0f}%) 1-step/loss + "
            f"{len(ddim_bench_indices)} DDIM-{args.val_sample_steps}"
            if val_sample_every_cfg > 0
            else " | Bench=off (post-train 100% val via scripts/select_best_val.py)"
        )
        early_stop_min_steps = max(0, int(getattr(args, "early_stop_min_steps", 15000)))
        patience_desc = (
            f"Patience={int(args.patience)} (min_steps={early_stop_min_steps:,}, "
            f"min_delta={float(args.early_stop_min_delta):g})"
            if int(args.patience) > 0
            else "Patience=off"
        )
        write_log(
            f"Eval  | Quick (every {args.val_loss_every:,} steps, stratified): "
            f"{len(quick_1step_indices):,} 1-step/loss ({args.val_loss_timesteps}t) + "
            f"{len(ddim_quick_indices)} DDIM-{args.val_sample_steps}"
            f"{bench_desc} | "
            f"GridSave={int(getattr(args, 'val_grid_every', 0)):,} | "
            f"{patience_desc} | "
            f"Viz={viz_indices} (no title)",
            log_path,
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
        use_structure=args.use_structure,
        ffc_use_fourier=args.ffc_use_fourier,
        use_ffc_skip=args.use_ffc_skip,
        use_diag_dist=args.use_diag_dist,
    ).to(device)
    # Conditional PatchGAN: [map, mask, masked] in channels_last for Hopper Tensor Cores.
    disc = PatchDiscriminator(in_channels=3).to(
        device=device,
        memory_format=(
            torch.channels_last if device.type == "cuda" else torch.contiguous_format
        ),
    )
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
        sel_detail = f"{best_selection} (min_step={args.best_min_step})"
        write_log(
            f"Optim | max_steps={args.max_steps} early_eval_step={args.early_eval_step} "
            f"val_loss_every={args.val_loss_every} "
            f"val_sample_every={args.val_sample_every} save_every={args.save_every} "
            f"log_every={args.log_every} | grad_accum={grad_accum_steps} | "
            f"lr={args.lr:g}->{args.min_lr:g} d_lr={float(args.d_lr):g} "
            f"wd={args.weight_decay:g} warmup_steps={args.warmup_steps} "
            f"grad_clip={args.grad_clip:g} | ema={float(args.ema_decay):g} (warmup=on) | "
            f"compile={bool(args.use_compile)} | selection={sel_detail}",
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

    optimizer_g = _make_adamw(
        param_groups(model, args.weight_decay), lr=args.lr, device=device
    )
    optimizer_d = _make_adamw(
        param_groups(disc, args.weight_decay), lr=float(args.d_lr), device=device
    )
    scheduler = build_warmup_cosine_scheduler(
        optimizer_g,
        warmup_steps=int(args.warmup_steps),
        total_steps=int(args.max_steps),
        min_lr=args.min_lr,
        base_lr=args.lr,
    )

    best_score = float("-inf")
    best_val_loss = float("inf")
    best_early_stop_score = float("-inf")
    evals_no_improve = 0
    early_stop_min_steps = max(0, int(getattr(args, "early_stop_min_steps", 15000)))
    early_stop_min_delta = float(getattr(args, "early_stop_min_delta", 1.0e-4))
    if early_stop_min_delta < 0.0:
        raise ValueError(
            f"early_stop_min_delta must be >= 0, got {early_stop_min_delta}"
        )
    ssim_unlocked = False
    adv_unlocked = False
    struct_unlocked = False
    global_step = 0
    sel_history: List[Dict[str, float]] = []
    best_step: Optional[int] = None
    data_cursor = (0, 0)
    error_specs = _enabled_error_specs(loss_cfg)
    error_titles = dict(error_specs)
    hist_steps: list[int] = []
    hist_errors: Dict[str, Tuple[List[float], List[float]]] = {
        k: ([], []) for k, _ in error_specs
    }
    max_steps = int(args.max_steps)
    early_eval_step = max(0, int(args.early_eval_step))
    val_loss_every = max(1, int(args.val_loss_every))
    val_sample_every = max(0, int(args.val_sample_every))
    val_grid_every = max(0, int(getattr(args, "val_grid_every", 0)))
    save_every = max(0, int(args.save_every))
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
        if "best_val_loss" in ckpt:
            best_val_loss = float(ckpt["best_val_loss"])
        evals_no_improve = int(ckpt.get("evals_no_improve", 0))
        if ckpt.get("hist_steps"):
            hist_steps = [int(s) for s in ckpt["hist_steps"]]
        saved_hist_err = ckpt.get("hist_errors") or {}
        for k, _ in error_specs:
            if k in saved_hist_err:
                tr_l, va_l = saved_hist_err[k]
                hist_errors[k] = ([float(v) for v in tr_l], [float(v) for v in va_l])
        ssim_unlocked = bool(ckpt.get("ssim_unlocked", False))
        adv_unlocked = bool(ckpt.get("adv_unlocked", False))
        struct_unlocked = bool(ckpt.get("struct_unlocked", ssim_unlocked))
        global_step = int(ckpt.get("global_step", 0))
        data_cursor = _resume_data_cursor(ckpt, len(loaders["train"]))
        sel_history = list(ckpt.get("sel_history") or [])
        # Normalize legacy epoch-keyed history into step keys.
        for row in sel_history:
            if "step" not in row and "epoch" in row:
                row["step"] = int(row["epoch"])
        best_step = ckpt.get("best_step", ckpt.get("best_epoch"))
        if "best_early_stop_score" in ckpt:
            best_early_stop_score = float(ckpt["best_early_stop_score"])
        elif sel_history:
            min_step = int(args.best_min_step)
            scores = [
                masked_selection_score(
                    {
                        "hicrep_masked": row.get("hicrep", float("nan")),
                        "ssim_masked": row.get("ssim", float("nan")),
                        "fid_masked": row.get("fid", float("nan")),
                        "psnr_masked": row.get("psnr", float("nan")),
                    },
                    w_psnr=float(args.best_psnr_weight),
                    w_ssim=float(args.best_ssim_weight),
                    w_fid=float(args.best_fid_weight),
                    w_hicrep=float(args.best_hicrep_weight),
                    psnr_scale=float(getattr(args, "best_psnr_scale", 40.0)),
                    ssim_scale=float(getattr(args, "best_ssim_scale", 1.0)),
                    fid_scale=float(getattr(args, "best_fid_scale", 400.0)),
                    hicrep_scale=float(getattr(args, "best_hicrep_scale", 1.0)),
                )
                for row in sel_history
                if int(row.get("step", row.get("epoch", -1))) >= min_step
            ]
            finite_scores = [s for s in scores if math.isfinite(s)]
            if finite_scores:
                best_early_stop_score = max(finite_scores)
        elif str(args.best_selection).strip().lower() != "balanced" and math.isfinite(best_score):
            best_early_stop_score = best_score
        ema_ckpt = ckpt.get("ema_model", ckpt.get("ema"))
        if ema is not None and ema_ckpt is not None:
            ema_state = {
                k: v
                for k, v in ema_ckpt.items()
                if k not in ("pos_embed", "structure_pos_embed")
            }
            ema.module.load_state_dict(ema_state, strict=False)
            ema.num_updates = int(ckpt.get("ema_updates", global_step))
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

    if device.type == "cuda" and bool(args.use_compile):
        compiled = _compile_dit_stages(unwrap_model(model))
        disc_compiled = False
        if float(loss_cfg.d_r1_gamma) <= 0.0 and hasattr(torch, "compile"):
            # R1 penalty uses create_graph=True, which conflicts with compiled donated buffers.
            unwrap_model(disc).compile()
            disc_compiled = True
        if main and compiled:
            disc_note = " + PatchDiscriminator" if disc_compiled else ""
            write_log(f"Enabled torch.compile on DiT stages{disc_note}", log_path)
    elif main and device.type == "cuda":
        write_log("Disabled torch.compile (--no-use-compile)", log_path)

    train_t0 = time.perf_counter()
    batch_iter = _infinite_batches(
        loaders["train"],
        samplers["train"],
        start_epoch=data_cursor[0],
        start_batch=data_cursor[1],
    )

    def _fmt4(key: str, src: Dict[str, float]) -> str:
        if key not in src:
            return ""
        val = float(src[key])
        return "" if not math.isfinite(val) else f"{val:.4f}"

    train_window_acc: Optional[Dict[str, Any]] = None
    last_metrics: Dict[str, float] = {}

    while global_step < max_steps:
        next_early = (
            early_eval_step
            if (early_eval_step > 0 and global_step < early_eval_step)
            else max_steps + 1
        )
        next_val_loss = ((global_step // val_loss_every) + 1) * val_loss_every
        next_val_sample = (
            ((global_step // val_sample_every) + 1) * val_sample_every
            if val_sample_every > 0
            else max_steps + 1
        )
        next_save = (
            ((global_step // save_every) + 1) * save_every
            if save_every > 0
            else max_steps + 1
        )
        next_grid = (
            ((global_step // val_grid_every) + 1) * val_grid_every
            if val_grid_every > 0
            else max_steps + 1
        )
        next_event = min(
            max_steps, next_early, next_val_loss, next_val_sample, next_save, next_grid
        )
        steps_this = max(1, next_event - global_step)

        chunk_used_ssim = ssim_unlocked
        chunk_used_struct = struct_unlocked
        chunk_used_adv = adv_unlocked

        (
            chunk_metrics,
            global_step,
            chunk_b_sums,
            chunk_b_cnts,
            updated_cursor,
        ) = train_steps(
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
            world_size=world_size,
            grad_accum_steps=grad_accum_steps,
        )
        if updated_cursor is not None:
            data_cursor = updated_cursor
        train_window_acc = _merge_train_window(
            train_window_acc,
            chunk_metrics,
            int(chunk_metrics.get("train_steps_done", steps_this)),
            chunk_b_sums,
            chunk_b_cnts,
        )
        last_metrics = chunk_metrics

        hit_early = early_eval_step > 0 and global_step == early_eval_step
        do_bench = val_sample_every > 0 and (
            global_step % val_sample_every == 0 or global_step >= max_steps
        )
        do_quick = (not do_bench) and (
            hit_early
            or global_step % val_loss_every == 0
            or global_step >= max_steps
        )
        do_eval = do_bench or do_quick
        do_periodic_save = save_every > 0 and (
            global_step % save_every == 0 or global_step >= max_steps
        )
        do_grid_save = val_grid_every > 0 and (
            global_step % val_grid_every == 0 or global_step >= max_steps
        )

        if do_eval:
            window_metrics = _finalize_train_window(train_window_acc)
            train_window_acc = None
            last_metrics = window_metrics
            mean_train_mse = float(window_metrics["train_mse"])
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
        else:
            window_metrics = chunk_metrics

        stop = False
        improved = False

        if do_eval or do_periodic_save or do_grid_save:
            barrier()
            if main:
                if device.type == "cuda" and do_eval:
                    torch.cuda.empty_cache()

                lr = float(optimizer_g.param_groups[0]["lr"])
                combined_metrics = dict(window_metrics)
                combined_metrics["lr"] = lr
                sel_score = float("nan")
                ddim_metrics_cur: Optional[Dict[str, float]] = None

                if do_eval and image_metrics is not None and n_val > 0:
                    pct_str = f"{bench_frac * 100:g}"
                    eval_type = f"bench_{pct_str}pct" if do_bench else "quick"
                    eval_tag = f"BENCH-{pct_str}%" if do_bench else "QUICK"
                    one_loader = bench_1step_loader if do_bench else quick_1step_loader
                    ddim_loader_cur = ddim_bench_loader if do_bench else ddim_quick_loader
                    sample_viz_path = os.path.join(
                        viz_dir, f"sample_step_{global_step:07d}.png"
                    )
                    val_loss_metrics, ddim_metrics, onestep_metrics = evaluate_val_pass(
                        eval_model,
                        one_step_loader=one_loader,
                        ddim_loader=ddim_loader_cur,
                        viz_indices=viz_indices,
                        schedule=schedule,
                        device=device,
                        image_metrics=image_metrics,
                        out_viz_path=sample_viz_path,
                        step=global_step,
                        prediction=prediction,
                        infer_t=infer_t,
                        loss_cfg=loss_cfg,
                        use_ssim=chunk_used_ssim,
                        use_struct=chunk_used_struct,
                        num_loss_timesteps=int(args.val_loss_timesteps),
                        num_sample_steps=int(args.val_sample_steps),
                        amp_dtype=amp_dtype,
                        seed=int(args.seed),
                    )
                    combined_metrics.update(val_loss_metrics)
                    combined_metrics.update(ddim_metrics)
                    combined_metrics.update(onestep_metrics)

                    n_ddim = int(ddim_metrics["n_ddim_samples"])
                    n_1step = int(onestep_metrics["n_1step_samples"])
                    score_bd = masked_composite_breakdown(
                        ddim_metrics,
                        w_psnr=float(args.best_psnr_weight),
                        w_ssim=float(args.best_ssim_weight),
                        w_fid=float(args.best_fid_weight),
                        w_hicrep=float(args.best_hicrep_weight),
                        psnr_scale=float(getattr(args, "best_psnr_scale", 40.0)),
                        ssim_scale=float(getattr(args, "best_ssim_scale", 1.0)),
                        fid_scale=float(getattr(args, "best_fid_scale", 400.0)),
                        hicrep_scale=float(getattr(args, "best_hicrep_scale", 1.0)),
                        allow_nonfinite_fid=(n_ddim < 2),
                    )
                    sel_score = score_bd.score
                    combined_metrics["sel_score"] = sel_score
                    ddim_metrics_cur = ddim_metrics

                    total_eval_time = float(val_loss_metrics["val_loss_time"])

                    write_log(
                        f"Step {global_step:,}/{max_steps:,} [{eval_tag}] | "
                        f"lr={lr:.2e} | gnorm={combined_metrics.get('grad_norm', float('nan')):.2f} | "
                        f"{combined_metrics.get('samples_per_sec', 0.0):.1f} samp/s | "
                        f"eval={_format_duration(total_eval_time)}",
                        log_path,
                    )
                    write_log(
                        "  Train   | "
                        + _format_train_metrics(
                            combined_metrics,
                            loss_cfg=loss_cfg,
                            used_ssim=chunk_used_ssim,
                            used_struct=chunk_used_struct,
                            used_adv=chunk_used_adv,
                        ),
                        log_path,
                    )
                    write_log(
                        "  Val     | "
                        + _format_val_loss_metrics(
                            val_loss_metrics,
                            loss_cfg=loss_cfg,
                            used_ssim=chunk_used_ssim,
                            used_struct=chunk_used_struct,
                        ),
                        log_path,
                    )
                    write_log(
                        f"  DDIM-{args.val_sample_steps:<2} (n={n_ddim:<4}) | "
                        f"HiCRep={ddim_metrics.get('hicrep_masked', float('nan')):.4f} | "
                        f"SSIM={ddim_metrics.get('ssim_masked', float('nan')):.4f} | "
                        f"PSNR={ddim_metrics.get('psnr_masked', float('nan')):.2f} | "
                        f"FID={ddim_metrics.get('fid_masked', float('nan')):.2f} | "
                        f"MSE={ddim_metrics.get('val_sample_mse_ddim', float('nan')):.4f} | "
                        f"composite={sel_score:.4f}",
                        log_path,
                    )
                    write_log(
                        f"  Score   | "
                        f"norm[HiCRep={score_bd.norm['hicrep']:.3f}, SSIM={score_bd.norm['ssim']:.3f}, "
                        f"PSNR={score_bd.norm['psnr']:.3f}, FID={score_bd.norm['fid']:.3f}] | "
                        f"contrib[HiCRep={score_bd.contrib['hicrep']:.4f}, SSIM={score_bd.contrib['ssim']:.4f}, "
                        f"PSNR={score_bd.contrib['psnr']:.4f}, FID={score_bd.contrib['fid']:.4f}] | "
                        f"total={sel_score:.4f}",
                        log_path,
                    )
                    write_log(
                        f"  1-Step  (n={n_1step:<4}) | "
                        f"HiCRep={onestep_metrics.get('onestep_hicrep_masked', float('nan')):.3f} | "
                        f"SSIM={onestep_metrics.get('onestep_ssim_masked', float('nan')):.3f} | "
                        f"FID={onestep_metrics.get('onestep_fid_masked', float('nan')):.1f} | "
                        f"PSNR={onestep_metrics.get('onestep_psnr_masked', float('nan')):.2f} | "
                        f"MSE={onestep_metrics.get('val_sample_mse_1step', float('nan')):.4f}",
                        log_path,
                    )

                    loss_row: Dict[str, object] = {
                        "step": global_step,
                        "eval_type": eval_type,
                        "train_total_loss": _fmt4("train_loss", combined_metrics),
                        "val_total_loss": _fmt4("val_total_loss", val_loss_metrics),
                        "train_mse": _fmt4("train_mse", combined_metrics),
                        "val_mse": _fmt4("val_mse", val_loss_metrics),
                    }
                    append_csv_row(loss_csv, loss_row, loss_fields)

                    def _fmt_f4(v: float) -> str:
                        return f"{v:.4f}" if math.isfinite(v) else ""

                    append_csv_row(
                        ddim_csv,
                        {
                            "step": global_step,
                            "eval_type": eval_type,
                            "hicrep": _fmt4("hicrep_masked", ddim_metrics),
                            "ssim": _fmt4("ssim_masked", ddim_metrics),
                            "psnr": _fmt4("psnr_masked", ddim_metrics),
                            "fid": _fmt4("fid_masked", ddim_metrics),
                            "sel_score": _fmt_f4(sel_score),
                            "hicrep_norm": _fmt_f4(score_bd.norm["hicrep"]),
                            "ssim_norm": _fmt_f4(score_bd.norm["ssim"]),
                            "psnr_norm": _fmt_f4(score_bd.norm["psnr"]),
                            "fid_norm": _fmt_f4(score_bd.norm["fid"]),
                            "hicrep_contrib": _fmt_f4(score_bd.contrib["hicrep"]),
                            "ssim_contrib": _fmt_f4(score_bd.contrib["ssim"]),
                            "psnr_contrib": _fmt_f4(score_bd.contrib["psnr"]),
                            "fid_contrib": _fmt_f4(score_bd.contrib["fid"]),
                        },
                        ddim_fields,
                    )
                    append_csv_row(
                        onestep_csv,
                        {
                            "step": global_step,
                            "eval_type": eval_type,
                            "hicrep": _fmt4("onestep_hicrep_masked", onestep_metrics),
                            "ssim": _fmt4("onestep_ssim_masked", onestep_metrics),
                            "fid": _fmt4("onestep_fid_masked", onestep_metrics),
                            "psnr": _fmt4("onestep_psnr_masked", onestep_metrics),
                        },
                        onestep_fields,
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
                            tr_list.append(
                                float(combined_metrics.get(f"train_{key}", float("nan")))
                            )
                            va_list.append(
                                float(val_loss_metrics.get(f"val_{key}", float("nan")))
                            )
                    plot_train_val_errors(
                        hist_steps,
                        hist_errors,
                        out_path=None,
                        titles=error_titles,
                        separate_dir=os.path.join(
                            os.path.dirname(loss_plot) or args.output_dir, "loss_plots"
                        ),
                        zoom=False,
                    )
                    cur_val_total = float(
                        val_loss_metrics.get("val_total_loss", float("inf"))
                    )
                    # Only compare/select across evaluations with identical DDIM sample count (avoids FID n-bias).
                    allow_selection = (not do_bench) or (
                        len(ddim_bench_indices) == len(ddim_quick_indices)
                    )
                    if allow_selection and math.isfinite(cur_val_total) and cur_val_total < best_val_loss:
                        best_val_loss = cur_val_total
                        save_best_weights(
                            best_val_loss_path,
                            eval_model,
                            global_step,
                            -best_val_loss,
                            val_loss_metrics,
                        )

                    if allow_selection and best_selection == "balanced":
                        sel_weights = {
                            "hicrep": float(args.best_hicrep_weight),
                            "ssim": float(args.best_ssim_weight),
                            "fid": float(args.best_fid_weight),
                            "psnr": float(args.best_psnr_weight),
                        }
                        sel_history.append(
                            {
                                "step": int(global_step),
                                "epoch": int(global_step),
                                "hicrep": float(
                                    ddim_metrics.get("hicrep_masked", float("nan"))
                                ),
                                "psnr": float(
                                    ddim_metrics.get("psnr_masked", float("nan"))
                                ),
                                "ssim": float(
                                    ddim_metrics.get("ssim_masked", float("nan"))
                                ),
                                "fid": float(
                                    ddim_metrics.get("fid_masked", float("nan"))
                                ),
                            }
                        )
                        new_best, best_norm, front = balanced_pick(
                            sel_history,
                            min_step=int(args.best_min_step),
                            weights=sel_weights,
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
                                ddim_metrics,
                            )
                        for fname in os.listdir(pareto_dir):
                            if not (
                                (fname.startswith("step_") or fname.startswith("epoch_"))
                                and fname.endswith(".pt")
                            ):
                                continue
                            try:
                                stem = (
                                    fname[len("step_") : -len(".pt")]
                                    if fname.startswith("step_")
                                    else fname[len("epoch_") : -len(".pt")]
                                )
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
                            best_score = balanced_score(best_norm, weights=sel_weights)
                            shutil.copyfile(_pareto_file(best_step), best_path)
                        elif best_norm:
                            best_score = balanced_score(best_norm, weights=sel_weights)
                        if front and best_norm:
                            norm_str = ", ".join(
                                f"{k}={v:.3f}" for k, v in best_norm.items()
                            )
                            write_log(
                                f"  Pareto  | best_step={best_step} | front={front} | "
                                f"norm({norm_str})",
                                log_path,
                            )
                    elif allow_selection and global_step >= int(args.best_min_step) and math.isfinite(sel_score):
                        improved = (
                            not math.isfinite(best_score)
                            or (
                                sel_score >= best_score + early_stop_min_delta
                                if early_stop_min_delta > 0.0
                                else sel_score > best_score
                            )
                        )
                        if improved:
                            best_score = float(sel_score)
                            best_step = global_step
                            save_best_weights(
                                best_path,
                                eval_model,
                                global_step,
                                best_score,
                                ddim_metrics,
                            )
                            os.makedirs(candidates_dir, exist_ok=True)
                            save_best_weights(
                                os.path.join(candidates_dir, f"step_{global_step:07d}.pt"),
                                eval_model,
                                global_step,
                                best_score,
                                ddim_metrics,
                            )

                    if allow_selection and improved:
                        src_viz = os.path.join(
                            viz_dir, f"sample_step_{int(best_step):07d}.png"
                        )
                        if os.path.isfile(src_viz):
                            shutil.copyfile(src_viz, best_viz_path)
                        elif viz_indices:
                            visualize_gt_masked_pred(
                                eval_model,
                                val_dataset,
                                viz_indices,
                                schedule,
                                device,
                                best_viz_path,
                                int(best_step),
                                prediction=prediction,
                                infer_t=infer_t,
                                amp_dtype=amp_dtype,
                                show_titles=False,
                            )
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
                                "hicrep": ddim_metrics.get("hicrep_masked", float("nan")),
                                "psnr": ddim_metrics.get("psnr_masked", float("nan")),
                                "ssim": ddim_metrics.get("ssim_masked", float("nan")),
                                "fid": ddim_metrics.get("fid_masked", float("nan")),
                            }
                        write_log(
                            f"  NewBest | step={best_step} | score={best_score:.4f} | "
                            f"HiCRep={float(best_row.get('hicrep', float('nan'))):.3f} | "
                            f"SSIM={float(best_row['ssim']):.3f} | "
                            f"FID={float(best_row['fid']):.1f} | "
                            f"PSNR={float(best_row['psnr']):.2f} | "
                            f"viz={best_viz_path}",
                            log_path,
                        )

                    diverged = _has_nonfinite_val_metrics(
                        val_loss_metrics, ddim_metrics, sel_score, n_ddim
                    )
                    if allow_selection:
                        best_early_stop_score, evals_no_improve, es_div = _update_early_stopping(
                            sel_score,
                            best_early_stop_score,
                            evals_no_improve,
                            global_step=global_step,
                            min_step=early_stop_min_steps,
                            min_delta=early_stop_min_delta,
                        )
                        diverged = diverged or es_div

                    patience_stop = (
                        allow_selection
                        and int(args.patience) > 0
                        and int(global_step) >= early_stop_min_steps
                        and evals_no_improve >= int(args.patience)
                    )
                    stop = diverged or patience_stop
                    if diverged:
                        write_log(
                            f"Early stopping (divergence guard) at step {global_step}: "
                            "non-finite validation metrics detected.",
                            log_path,
                        )
                    elif patience_stop:
                        write_log(
                            f"Early stopping at step {global_step} "
                            f"(no composite score gain >= {early_stop_min_delta:g} "
                            f"for {args.patience} evals past {early_stop_min_steps:,} steps; "
                            f"best_score={best_early_stop_score:.4f})",
                            log_path,
                        )

                if do_grid_save:
                    os.makedirs(grid_dir, exist_ok=True)
                    grid_file = os.path.join(grid_dir, f"step_{global_step:07d}.pt")
                    save_best_weights(
                        grid_file,
                        eval_model,
                        global_step,
                        sel_score,
                        ddim_metrics_cur,
                    )

                if do_periodic_save or improved or stop:
                    save_checkpoint(
                        ckpt_path,
                        model,
                        disc,
                        optimizer_g,
                        optimizer_d,
                        scheduler,
                        global_step,
                        best_score,
                        combined_metrics,
                        adv_unlocked=adv_unlocked,
                        ssim_unlocked=ssim_unlocked,
                        struct_unlocked=struct_unlocked,
                        ema=ema,
                        global_step=global_step,
                        sel_history=sel_history,
                        best_epoch=best_step,
                        best_val_loss=best_val_loss,
                        best_early_stop_score=best_early_stop_score,
                        evals_no_improve=evals_no_improve,
                        hist_steps=hist_steps,
                        hist_errors=hist_errors,
                        data_cursor=data_cursor,
                    )
                    write_log(f"  Saved checkpoint -> {ckpt_path}", log_path)

            barrier()

        if distributed:
            flag = torch.tensor(
                [1 if (main and stop) else 0], device=device, dtype=torch.int32
            )
            dist.broadcast(flag, src=0)
            stop = bool(flag.item())
        if stop:
            break

    if main:
        train_elapsed = time.perf_counter() - train_t0
        if bool(args.run_final_eval) and "test" in loaders:
            test_metrics = evaluate(
                eval_model,
                loaders["test"],
                schedule,
                device,
                image_metrics=image_metrics,
                prediction=prediction,
                infer_t=infer_t,
                amp_dtype=amp_dtype,
            )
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
        run_elapsed = time.perf_counter() - run_t0
        write_log(
            f"Run finished | step={global_step:,}/{max_steps:,} | "
            f"train_time={_format_duration(train_elapsed)} | "
            f"total_time={_format_duration(run_elapsed)} | "
            f"last_train_mse={last_metrics.get('train_mse', float('nan')):.4f} | "
            f"log={log_path}",
            log_path,
        )

    cleanup_distributed()


def parse_args(argv: Optional[list[str]] = None) -> argparse.Namespace:
    pre = argparse.ArgumentParser(add_help=False)
    pre.add_argument("--config", type=str, default=str(DEFAULT_CONFIG_PATH))
    pre.add_argument("--out-folder-name", type=str, default=None)
    pre_args, _ = pre.parse_known_args(argv)
    d = config_to_train_defaults(
        load_config(pre_args.config, out_folder_name=pre_args.out_folder_name)
    )

    p = argparse.ArgumentParser(description="Train Diffusion Vision Transformer (Hi-C)")
    p.add_argument("--config", type=str, default=str(DEFAULT_CONFIG_PATH))
    p.add_argument(
        "--out-folder-name",
        type=str,
        default=d["out_folder_name"],
        help="Optional subfolder under dir.output for all run outputs.",
    )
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
    p.add_argument(
        "--max-steps",
        "--total-steps",
        dest="max_steps",
        type=int,
        default=d["max_steps"],
        help="Total optimizer steps.",
    )
    p.add_argument(
        "--grad-accum-steps",
        type=int,
        default=d["grad_accum_steps"],
        help="Gradient accumulation micro-batches per optimizer step.",
    )
    p.add_argument(
        "--early-eval-step",
        type=int,
        default=d["early_eval_step"],
        help="Run one early Tier 1 + Tier 2 sanity eval & stage unlock at this step (0 disables).",
    )
    p.add_argument(
        "--val-loss-every",
        "--eval-every",
        dest="val_loss_every",
        type=int,
        default=d["val_loss_every"],
        help="Tier 1 fast 1-NFE validation loss check interval (steps).",
    )
    p.add_argument(
        "--val-sample-every",
        type=int,
        default=d["val_sample_every"],
        help="Tier 2 reverse-diffusion sampling + image metrics interval (steps; 0 disables).",
    )
    p.add_argument(
        "--eval-batch-size",
        type=int,
        default=d["eval_batch_size"],
        help="Validation/eval batch size (independent of training batch_size).",
    )
    p.add_argument(
        "--val-loss-samples",
        type=int,
        default=d["val_loss_samples"],
        help="Fixed validation subset size for Tier 1 loss check.",
    )
    p.add_argument(
        "--val-loss-timesteps",
        type=int,
        default=d["val_loss_timesteps"],
        help="Number of evenly spaced stratified timesteps per sample in Tier 1.",
    )
    p.add_argument(
        "--val-sample-count",
        type=int,
        default=d["val_sample_count"],
        help="Quick-check validation sample count for multi-step DDIM.",
    )
    p.add_argument(
        "--val-bench-fraction",
        type=float,
        default=d["val_bench_fraction"],
        help="Fraction of val split evaluated at benchmark steps (1-NFE loss & 1-step).",
    )
    p.add_argument(
        "--val-bench-ddim-samples",
        type=int,
        default=d["val_bench_ddim_samples"],
        help="Benchmark validation sample count for multi-step DDIM.",
    )
    p.add_argument(
        "--sanity-samples",
        type=int,
        default=None,
        help="Optional override setting val_loss_samples, val_sample_count, and val_bench_ddim_samples together.",
    )
    p.add_argument(
        "--val-sample-steps",
        type=int,
        default=d["val_sample_steps"],
        help="DDIM reverse steps for Tier 2 sampling.",
    )
    p.add_argument(
        "--val-grid-every",
        type=int,
        default=d["val_grid_every"],
        help="Save lightweight EMA weights to checkpoints/grid/ every N steps for 100%%-val selection (0 disables).",
    )
    p.add_argument("--log-every", type=int, default=d["log_every"])
    p.add_argument("--batch-size", type=int, default=d["batch_size"])
    p.add_argument("--lr", type=float, default=d["lr"])
    p.add_argument("--min-lr", type=float, default=d["min_lr"])
    p.add_argument("--weight-decay", type=float, default=d["weight_decay"])
    p.add_argument("--warmup-steps", type=int, default=d["warmup_steps"])
    p.add_argument("--grad-clip", type=float, default=d["grad_clip"])
    p.add_argument(
        "--patience",
        "--early-stop-patience",
        dest="patience",
        type=int,
        default=d["patience"],
        help="Early-stop after N evals without composite score gain >= early_stop_min_delta; 0 disables.",
    )
    p.add_argument(
        "--early-stop-min-steps",
        type=int,
        default=d["early_stop_min_steps"],
        help="Grace period (optimizer steps) before early stopping can trigger.",
    )
    p.add_argument(
        "--early-stop-min-delta",
        type=float,
        default=d["early_stop_min_delta"],
        help="Minimum composite score improvement required to reset early-stopping patience.",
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
        "--use-compile",
        action=argparse.BooleanOptionalAction,
        default=d["use_compile"],
        help="Enable torch.compile on DiT/FFC/conv_head stages.",
    )
    p.add_argument(
        "--run-final-eval",
        action=argparse.BooleanOptionalAction,
        default=d["run_final_eval"],
        help="Run full test-set evaluation at the end of training (default off; use scripts/infer.py).",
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
        choices=("optimal", "composite", "weighted", "balanced"),
        help="optimal/composite/weighted: scale-balanced [0,1] priority-weighted score "
        "on masked HiCRep/SSIM/PSNR/FID; balanced: Pareto front + min-max normalization.",
    )
    p.add_argument(
        "--best-min-step",
        type=int,
        default=d["best_min_step"],
        help="Ignore early steps below this for best selection.",
    )
    p.add_argument(
        "--select-top-k",
        type=int,
        default=d["select_top_k"],
        help="Number of top candidate checkpoints to evaluate on full validation.",
    )
    p.add_argument(
        "--best-hicrep-weight",
        type=float,
        default=d["best_hicrep_weight"],
        help="Priority weight on hicrep_masked in best-model selection.",
    )
    p.add_argument(
        "--best-psnr-weight",
        type=float,
        default=d["best_psnr_weight"],
        help="Priority weight on psnr_masked in best-model selection.",
    )
    p.add_argument(
        "--best-ssim-weight",
        type=float,
        default=d["best_ssim_weight"],
        help="Priority weight on ssim_masked in best-model selection.",
    )
    p.add_argument(
        "--best-fid-weight",
        type=float,
        default=d["best_fid_weight"],
        help="Priority weight on fid_masked in best-model selection.",
    )
    p.add_argument("--best-hicrep-scale", type=float, default=d["best_hicrep_scale"])
    p.add_argument("--best-ssim-scale", type=float, default=d["best_ssim_scale"])
    p.add_argument("--best-psnr-scale", type=float, default=d["best_psnr_scale"])
    p.add_argument("--best-fid-scale", type=float, default=d["best_fid_scale"])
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
        "--cache-features",
        action=argparse.BooleanOptionalAction,
        default=d["cache_features"],
        help="Cache static normalized maps and edge/line/dot structures on disk.",
    )
    p.add_argument(
        "--cache-dir",
        type=str,
        default=d["cache_dir"],
        help="Feature cache directory (default: <img_dir>/.hicpaint_cache).",
    )
    p.add_argument(
        "--max-zero-frac",
        type=float,
        default=d["max_zero_frac"],
        help="Drop train/val maps with zero fraction > MAX_ZERO_FRAC "
        "(default 0.5; >= 1.0 disables).",
    )
    p.add_argument(
        "--filter-test-sparse",
        dest="test_max_zero_frac",
        nargs="?",
        type=float,
        const=0.5,
        default=d["max_zero_frac"],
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
    p.add_argument(
        "--use-structure",
        action=argparse.BooleanOptionalAction,
        default=d["use_structure"],
    )
    p.add_argument(
        "--ffc-use-fourier",
        action=argparse.BooleanOptionalAction,
        default=d["ffc_use_fourier"],
    )
    p.add_argument(
        "--use-ffc-skip",
        action=argparse.BooleanOptionalAction,
        default=d["use_ffc_skip"],
    )
    p.add_argument(
        "--use-diag-dist",
        action=argparse.BooleanOptionalAction,
        default=d["use_diag_dist"],
    )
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
    args = p.parse_args(argv)
    if args.sanity_samples is not None:
        args.val_loss_samples = int(args.sanity_samples)
        args.val_sample_count = int(args.sanity_samples)
        args.val_bench_ddim_samples = int(args.sanity_samples)
    if args.output_dir != d["output_dir"]:
        if args.checkpoint_dir == d["checkpoint_dir"]:
            args.checkpoint_dir = os.path.join(args.output_dir, "checkpoints")
        if args.log_path == d["log_path"]:
            args.log_path = os.path.join(args.output_dir, "train.log")
        if args.val_metrics_csv == d["val_metrics_csv"]:
            args.val_metrics_csv = os.path.join(args.output_dir, "val_metrics_ddim.csv")
        if args.loss_plot == d["loss_plot"]:
            args.loss_plot = os.path.join(args.output_dir, "train_val_loss_plot.png")
    return args


def main(argv: Optional[list[str]] = None) -> None:
    args = parse_args(argv)
    train(args)


if __name__ == "__main__":
    main()
