from __future__ import annotations

import argparse
import json
import math
import os
import shutil
import time
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Set, Tuple

import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

from src.configs import DEFAULT_CONFIG_PATH, config_to_train_defaults, load_config
from src.data_loader.load_data import MASK_PLACEMENTS, CustomDataset
from src.metric import (
    MetricAccumulator,
    SharedMetricExtractor,
    ValImageMetrics,
    balanced_pick,
    balanced_score,
    masked_selection_score,
)
from src.model import DiffusionTransformer
from src.test_lib import _labels_from_path, group_indices_by_dataset_chromosome
from src.train_lib import (
    _amp_dtype,
    _autocast,
    stratified_subset_indices,
)
from src.utils import (
    DiffusionSchedule,
    append_csv_row,
    compile_dit_stages as _compile_dit_stages,
    enable_fast_cuda as _enable_fast_cuda,
    make_dataloader as _make_dataloader,
    prepare_batch as _prepare_batch,
    resolve_device as _resolve_device,
    write_log,
)

RANKING_FIELDS = [
    "step",
    "source",
    "selected",
    "full_hicrep",
    "full_ssim",
    "full_fid",
    "full_psnr",
    "full_score",
    "unseen_hicrep",
    "unseen_ssim",
    "unseen_fid",
    "unseen_psnr",
    "proxy_hicrep",
    "proxy_ssim",
    "proxy_fid",
    "proxy_psnr",
    "eval_time_s",
    "checkpoint",
]

GROUP_FIELDS = [
    "dataset",
    "chromosome",
    "n",
    "hicrep",
    "ssim",
    "fid",
    "psnr",
]


@dataclass
class CandidateCkpt:
    """Candidate checkpoint queued for 100%-validation evaluation."""

    step: int
    source: str
    path: str


def _parse_step_from_ckpt(path: str, payload: object) -> int:
    if isinstance(payload, dict):
        for key in ("global_step", "best_step", "epoch"):
            val = payload.get(key)
            if val is not None:
                try:
                    return int(val)
                except (TypeError, ValueError):
                    pass
    base = os.path.basename(path)
    for prefix in ("step_", "epoch_"):
        if base.startswith(prefix) and base.endswith(".pt"):
            try:
                return int(base[len(prefix) : -len(".pt")])
            except ValueError:
                pass
    return -1


def discover_candidates(checkpoint_dir: str) -> List[CandidateCkpt]:
    """Collect unique-step EMA candidates from ``pareto/``, ``grid/``, and best files."""
    raw_entries: List[Tuple[str, str]] = []
    for folder, tag in (("pareto", "pareto"), ("grid", "grid")):
        sub = os.path.join(checkpoint_dir, folder)
        if os.path.isdir(sub):
            for fname in sorted(os.listdir(sub)):
                if fname.endswith(".pt"):
                    raw_entries.append((tag, os.path.join(sub, fname)))
    for fname, tag in (
        ("best_model.pt", "proxy_best"),
        ("best_val_loss.pt", "val_loss_best"),
    ):
        fpath = os.path.join(checkpoint_dir, fname)
        if os.path.isfile(fpath):
            raw_entries.append((tag, fpath))

    by_key: Dict[Tuple[int, str], CandidateCkpt] = {}
    for tag, fpath in raw_entries:
        try:
            payload = torch.load(fpath, map_location="cpu")
        except Exception:
            continue
        step = _parse_step_from_ckpt(fpath, payload)
        key = (step, "" if step >= 0 else os.path.abspath(fpath))
        if key not in by_key:
            by_key[key] = CandidateCkpt(step=step, source=tag, path=fpath)
        else:
            existing = by_key[key]
            tags = existing.source.split("+")
            if tag not in tags:
                existing.source = "+".join(tags + [tag])
    return sorted(by_key.values(), key=lambda c: (c.step < 0, c.step, c.path))


def _extract_ckpt_state(ckpt_path: str) -> Tuple[Dict[str, torch.Tensor], int]:
    """Load EMA (or model) state dict on CPU and infer class-embedder row count."""
    payload = torch.load(ckpt_path, map_location="cpu")
    if isinstance(payload, dict) and payload.get("ema_model") is not None:
        state = payload["ema_model"]
    elif isinstance(payload, dict) and "model" in payload:
        state = payload["model"]
    else:
        state = payload
    y_key = "y_embedder.embedding_table.weight"
    y_rows = int(state[y_key].shape[0]) if y_key in state else 1
    filtered = {
        k: v
        for k, v in state.items()
        if k not in ("pos_embed", "structure_pos_embed")
    }
    return filtered, y_rows


def _build_eval_model(
    args: argparse.Namespace,
    y_rows: int,
    device: torch.device,
    use_compile: bool,
) -> Tuple[DiffusionTransformer, bool]:
    """Instantiate DiT on ``device`` and optionally compile heavy stages once."""
    model = DiffusionTransformer(
        img_size=args.image_size,
        patch_size=args.patch_size,
        in_channels=3,
        hidden_size=args.hidden_size,
        depth=args.depth,
        num_heads=args.num_heads,
        class_dropout_prob=0.1 if y_rows > 1 else 0.0,
        num_classes=1,
        learn_sigma=args.learn_sigma,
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
    model.eval()
    compiled = False
    if device.type == "cuda" and use_compile:
        compiled = _compile_dit_stages(model)
    return model, compiled


def _load_model_weights(
    args: argparse.Namespace,
    ckpt_path: str,
    device: torch.device,
) -> DiffusionTransformer:
    """Instantiate DiT from ``args`` and load EMA (or model) weights from ``ckpt_path``."""
    filtered, y_rows = _extract_ckpt_state(ckpt_path)
    model, _ = _build_eval_model(args, y_rows=y_rows, device=device, use_compile=False)
    model.load_state_dict(filtered, strict=False)
    model.eval()
    return model


def _load_proxy_indices(
    output_dir: str,
    val_dataset: object,
    n_proxy: int,
    seed: int,
) -> Set[int]:
    """Load saved proxy indices or deterministically reconstruct the stratified subset."""
    n_val = len(val_dataset)  # type: ignore[arg-type]
    meta_path = os.path.join(output_dir, "val_proxy_indices.json")
    if os.path.isfile(meta_path):
        try:
            with open(meta_path, "r", encoding="utf-8") as f:
                meta = json.load(f)
            if int(meta.get("n_val", -1)) == n_val and meta.get("proxy_indices"):
                return {int(i) for i in meta["proxy_indices"]}
        except Exception:
            pass
    val_paths = getattr(val_dataset, "image_paths", None)
    idx_list = stratified_subset_indices(
        range(n_val), val_paths, min(int(n_proxy), n_val), [], seed=int(seed) + 19
    )
    return {int(i) for i in idx_list}


@torch.inference_mode()
def _evaluate_candidate(
    model: DiffusionTransformer,
    loader: DataLoader,
    schedule: DiffusionSchedule,
    device: torch.device,
    proxy_set: Set[int],
    full_meter: ValImageMetrics,
    proxy_meter: ValImageMetrics,
    unseen_meter: ValImageMetrics,
    num_sample_steps: int,
    prediction: str,
    infer_t: int,
    amp_dtype: Optional[torch.dtype],
    seed: int,
    proxy_mask_cpu: Optional[torch.Tensor] = None,
) -> Tuple[Dict[str, float], Dict[str, float], Dict[str, float]]:
    """Run one DDIM pass over 100% of ``val`` while splitting full / proxy / unseen meters."""
    full_meter.reset()
    proxy_meter.reset()
    unseen_meter.reset()
    n_proxy_seen = 0
    n_unseen_seen = 0
    offset = 0
    gen = torch.Generator(device=device)

    for batch_idx, batch in enumerate(tqdm(loader, desc="100% Val DDIM", leave=False)):
        gt, mask, masked, structure = _prepare_batch(batch, device)
        gt = gt.float()
        mask = mask.float()
        masked = masked.float()
        b = gt.shape[0]
        y = torch.zeros(b, dtype=torch.long, device=device)
        gen.manual_seed(int(seed) + batch_idx * 1009)
        with _autocast(device, amp_dtype):
            if int(num_sample_steps) > 1:
                pred = schedule.inpaint(
                    model,
                    mask,
                    masked,
                    y=y,
                    num_steps=int(num_sample_steps),
                    eta=0.0,
                    prediction=prediction,
                    structure=structure,
                    generator=gen,
                ).float()
            else:
                pred = schedule.inpaint_onestep(
                    model,
                    mask,
                    masked,
                    y=y,
                    t_value=infer_t,
                    prediction=prediction,
                    structure=structure,
                    generator=gen,
                ).float()

        full_meter.update(pred, gt, mask)
        if proxy_mask_cpu is not None:
            in_proxy = proxy_mask_cpu[offset : offset + b].to(device, non_blocking=True)
        else:
            in_proxy = torch.tensor(
                [(offset + k) in proxy_set for k in range(b)],
                device=device,
                dtype=torch.bool,
            )
        if bool(in_proxy.any().item()):
            proxy_meter.update(pred[in_proxy], gt[in_proxy], mask[in_proxy])
            n_proxy_seen += int(in_proxy.sum().item())
        in_unseen = ~in_proxy
        if bool(in_unseen.any().item()):
            unseen_meter.update(pred[in_unseen], gt[in_unseen], mask[in_unseen])
            n_unseen_seen += int(in_unseen.sum().item())
        offset += b

    full_res = dict(full_meter.compute())
    proxy_res = dict(proxy_meter.compute()) if n_proxy_seen > 0 else {}
    unseen_res = dict(unseen_meter.compute()) if n_unseen_seen > 0 else {}
    return full_res, proxy_res, unseen_res


@torch.inference_mode()
def _evaluate_by_group(
    model: DiffusionTransformer,
    loader: DataLoader,
    val_paths: Sequence[str],
    schedule: DiffusionSchedule,
    device: torch.device,
    num_sample_steps: int,
    prediction: str,
    infer_t: int,
    amp_dtype: Optional[torch.dtype],
    seed: int,
) -> List[Tuple[str, str, int, Dict[str, float]]]:
    """Compute per-``(dataset, chromosome)`` 100%-val breakdown for the winning model."""
    by_group = group_indices_by_dataset_chromosome(val_paths)
    val_keys = [_labels_from_path(p) for p in val_paths]
    extractor = SharedMetricExtractor().to(device)
    extractor.eval()
    group_meters = {key: MetricAccumulator() for key in by_group}
    group_counts = {key: 0 for key in by_group}

    offset = 0
    gen = torch.Generator(device=device)
    for batch_idx, batch in enumerate(tqdm(loader, desc="Winner by group", leave=False)):
        gt, mask, masked, structure = _prepare_batch(batch, device)
        gt = gt.float()
        mask = mask.float()
        masked = masked.float()
        b = gt.shape[0]
        y = torch.zeros(b, dtype=torch.long, device=device)
        gen.manual_seed(int(seed) + batch_idx * 1009)
        with _autocast(device, amp_dtype):
            if int(num_sample_steps) > 1:
                pred = schedule.inpaint(
                    model,
                    mask,
                    masked,
                    y=y,
                    num_steps=int(num_sample_steps),
                    eta=0.0,
                    prediction=prediction,
                    structure=structure,
                    generator=gen,
                ).float()
            else:
                pred = schedule.inpaint_onestep(
                    model,
                    mask,
                    masked,
                    y=y,
                    t_value=infer_t,
                    prediction=prediction,
                    structure=structure,
                    generator=gen,
                ).float()

        feats = extractor.extract(pred, gt, mask)
        keys = val_keys[offset : offset + b]
        for key in set(keys):
            pos_list = [i for i, k in enumerate(keys) if k == key]
            group_meters[key].update(feats, indices=pos_list)
            group_counts[key] += len(pos_list)
        offset += b

    return [
        (dataset, chrom, group_counts[(dataset, chrom)], dict(group_meters[(dataset, chrom)].compute()))
        for dataset, chrom in by_group
    ]


def _fmt4(val: float) -> str:
    return "" if not math.isfinite(float(val)) else f"{float(val):.4f}"


def _pick_winner(
    rows: List[Dict[str, object]],
    args: argparse.Namespace,
) -> Tuple[int, List[int]]:
    """Select the winning candidate index on 100%-val metrics."""
    sel_weights = {
        "hicrep": float(args.best_hicrep_weight),
        "ssim": float(args.best_ssim_weight),
        "fid": float(args.best_fid_weight),
        "psnr": float(args.best_psnr_weight),
    }
    if str(args.best_selection).strip().lower() == "balanced":
        history = [
            {
                "step": idx,
                "hicrep": float(r["full_hicrep_raw"]),
                "ssim": float(r["full_ssim_raw"]),
                "fid": float(r["full_fid_raw"]),
                "psnr": float(r["full_psnr_raw"]),
            }
            for idx, r in enumerate(rows)
        ]
        # Filter by min_step only if at least one candidate meets it.
        min_step = int(args.best_min_step)
        eligible_idx = [i for i, r in enumerate(rows) if int(r["step"]) >= min_step]
        sub_hist = [history[i] for i in eligible_idx] if eligible_idx else history
        win_idx, _norm, front = balanced_pick(sub_hist, min_step=0, weights=sel_weights)
        if win_idx is None:
            win_idx = max(range(len(rows)), key=lambda i: float(rows[i]["full_score_raw"]))
        return int(win_idx), [int(rows[i]["step"]) for i in front]

    win_idx = max(range(len(rows)), key=lambda i: float(rows[i]["full_score_raw"]))
    return int(win_idx), [int(rows[win_idx]["step"])]


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    pre = argparse.ArgumentParser(add_help=False)
    pre.add_argument("--config", type=str, default=str(DEFAULT_CONFIG_PATH))
    pre_args, _ = pre.parse_known_args(argv)
    cfg = load_config(pre_args.config)
    d = config_to_train_defaults(cfg)

    p = argparse.ArgumentParser(
        description="Re-rank pareto/grid checkpoints on 100% of the validation set (never touches test)."
    )
    p.add_argument("--config", type=str, default=pre_args.config)
    p.add_argument("--device", type=str, default=d["device"])
    p.add_argument("--output-dir", type=str, default=d["output_dir"])
    p.add_argument("--checkpoint-dir", type=str, default=d["checkpoint_dir"])
    p.add_argument("--val-records", type=str, default=d["val_records"])
    p.add_argument("--record-prefix", type=str, default=d["record_prefix"])
    p.add_argument("--img-dir", type=str, default=d["img_dir"])
    p.add_argument("--eval-batch-size", type=int, default=d["eval_batch_size"])
    p.add_argument("--num-workers", type=int, default=d["num_workers"])
    p.add_argument("--seed", type=int, default=d["seed"])
    p.add_argument("--val-sample-steps", type=int, default=d["val_sample_steps"])
    p.add_argument("--val-sample-count", type=int, default=d["val_sample_count"])
    p.add_argument("--prediction", type=str, default=d["prediction"], choices=("x0", "eps"))
    p.add_argument("--infer-t", type=int, default=d["infer_t"])
    p.add_argument("--num-timesteps", type=int, default=d["num_timesteps"])
    p.add_argument("--image-size", type=int, default=d["image_size"])
    p.add_argument("--mask-size", type=int, default=d["mask_size"])
    p.add_argument("--mask-placement", choices=MASK_PLACEMENTS, default=d["mask_placement"])
    p.add_argument("--cache-features", action=argparse.BooleanOptionalAction, default=d["cache_features"])
    p.add_argument("--cache-dir", type=str, default=d["cache_dir"])
    p.add_argument("--use-amp", action=argparse.BooleanOptionalAction, default=d["use_amp"])
    p.add_argument("--best-selection", type=str, default=d["best_selection"], choices=("balanced", "weighted"))
    p.add_argument("--best-min-step", type=int, default=d["best_min_step"])
    p.add_argument("--best-hicrep-weight", type=float, default=d["best_hicrep_weight"])
    p.add_argument("--best-ssim-weight", type=float, default=d["best_ssim_weight"])
    p.add_argument("--best-fid-weight", type=float, default=d["best_fid_weight"])
    p.add_argument("--best-psnr-weight", type=float, default=d["best_psnr_weight"])
    p.add_argument("--patch-size", type=int, default=d["patch_size"])
    p.add_argument("--hidden-size", type=int, default=d["hidden_size"])
    p.add_argument("--depth", type=int, default=d["depth"])
    p.add_argument("--num-heads", type=int, default=d["num_heads"])
    p.add_argument("--structure-depth", type=int, default=d["structure_depth"])
    p.add_argument("--ffc-blocks", type=int, default=d["ffc_blocks"])
    p.add_argument("--ffc-ratio-global", type=float, default=d["ffc_ratio_global"])
    p.add_argument("--ffc-downsample", type=int, default=d["ffc_downsample"])
    p.add_argument("--lg-blocks", type=int, default=d["lg_blocks"])
    p.add_argument("--lg-window", type=int, default=d["lg_window"])
    p.add_argument("--lg-pool", type=int, default=d["lg_pool"])
    p.add_argument("--stem-channels", type=int, default=d["stem_channels"])
    p.add_argument("--mid-channels", type=int, default=d["mid_channels"])
    p.add_argument("--conv-head-blocks", type=int, default=d["conv_head_blocks"])
    p.add_argument("--mask-attn-bias", type=float, default=d["mask_attn_bias"])
    p.add_argument(
        "--max-zero-frac",
        type=float,
        default=0.5,
        help="Drop val maps with zero fraction > MAX_ZERO_FRAC (default 0.5; >= 1.0 disables).",
    )
    p.add_argument(
        "--filter-sparse",
        "--filter-val-sparse",
        dest="max_zero_frac",
        action="store_const",
        const=0.5,
        help="Enable sparsity filtering (drop maps with zero fraction > 0.5).",
    )
    p.add_argument(
        "--no-filter",
        "--no-filter-sparse",
        "--no-filter-val-sparse",
        dest="max_zero_frac",
        action="store_const",
        const=1.0,
        help="Disable sparsity filtering (keep all val samples).",
    )
    p.add_argument("--learn-sigma", action=argparse.BooleanOptionalAction, default=d["learn_sigma"])
    p.add_argument(
        "--use-compile",
        action=argparse.BooleanOptionalAction,
        default=d["use_compile"],
        help="Enable torch.compile on DiT stages for faster CUDA evaluation.",
    )
    p.add_argument(
        "--require-cuda",
        action="store_true",
        default=False,
        help="Fail instead of falling back to CPU when CUDA is requested but unavailable.",
    )
    p.add_argument(
        "--promote",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Copy the 100%%-val winner to checkpoints/best_model.pt (backing up proxy best).",
    )
    args = p.parse_args(argv)
    if not args.val_records and args.record_prefix:
        args.val_records = f"{args.record_prefix}.val"
    return args


def main(argv: Optional[Sequence[str]] = None) -> None:
    args = parse_args(argv)
    device = _resolve_device(args.device, require_cuda=bool(args.require_cuda))
    _enable_fast_cuda(device)
    amp_dtype = _amp_dtype(bool(args.use_amp), device)
    os.makedirs(args.output_dir, exist_ok=True)
    log_path = os.path.join(args.output_dir, "val_selection.log")
    ranking_csv = os.path.join(args.output_dir, "val_pareto_ranking.csv")
    group_csv = os.path.join(args.output_dir, "val_best_by_group.csv")

    candidates = discover_candidates(args.checkpoint_dir)
    if not candidates:
        raise FileNotFoundError(
            f"No candidate checkpoints found in {args.checkpoint_dir} (pareto/, grid/, or best_*.pt)."
        )

    cache_dir = (
        str(args.cache_dir or "").strip()
        or (os.path.join(args.img_dir, ".hicpaint_cache") if args.img_dir else None)
        if bool(args.cache_features)
        else None
    )
    max_zero_frac = float(args.max_zero_frac)
    if not (0.0 <= max_zero_frac <= 1.0):
        raise ValueError(f"max_zero_frac must be in [0, 1], got {max_zero_frac}")
    sparse_desc = (
        f"max_zero_frac={max_zero_frac:g}" if max_zero_frac < 1.0 else "sparse=all"
    )

    val_ds = CustomDataset(record_file=args.val_records, img_dir=args.img_dir).get_dataset(
        mask_size=args.mask_size,
        mask_placement=args.mask_placement,
        image_size=args.image_size,
        seed=int(args.seed),
        deterministic_masks=True,
        subset_fraction=1.0,
        max_zero_frac=max_zero_frac,
        cache_dir=cache_dir,
        verbose=True,
    )
    n_val = len(val_ds)
    if n_val == 0:
        raise RuntimeError(f"Validation dataset is empty: {args.val_records}")

    proxy_set = _load_proxy_indices(
        args.output_dir, val_ds, n_proxy=int(args.val_sample_count), seed=int(args.seed)
    )
    proxy_mask_cpu = torch.zeros(n_val, dtype=torch.bool)
    if proxy_set:
        valid_proxy = [i for i in proxy_set if 0 <= int(i) < n_val]
        if valid_proxy:
            proxy_mask_cpu[valid_proxy] = True

    loader = _make_dataloader(
        dataset=val_ds,
        batch_size=min(int(args.eval_batch_size), n_val),
        shuffle=False,
        num_workers=min(int(args.num_workers), 4),
        drop_last=False,
        pin_memory=(device.type == "cuda"),
    )
    schedule = DiffusionSchedule(num_timesteps=int(args.num_timesteps)).to(device)
    full_meter = ValImageMetrics().to(device)
    proxy_meter = ValImageMetrics().to(device)
    unseen_meter = ValImageMetrics().to(device)

    use_compile = bool(args.use_compile) and device.type == "cuda"
    write_log(
        f"100% Val Selection | device={device} compile={use_compile} | "
        f"candidates={len(candidates)} | n_val={n_val} "
        f"(proxy={len(proxy_set)}, unseen={n_val - len(proxy_set)}) | "
        f"{sparse_desc} | DDIM-{args.val_sample_steps}",
        log_path,
    )

    cached_model: Optional[DiffusionTransformer] = None
    cached_y_rows: Optional[int] = None

    def _get_model_for_ckpt(ckpt_path: str) -> DiffusionTransformer:
        nonlocal cached_model, cached_y_rows
        state, y_rows = _extract_ckpt_state(ckpt_path)
        if cached_model is None or cached_y_rows != y_rows:
            cached_model, _ = _build_eval_model(
                args, y_rows=y_rows, device=device, use_compile=use_compile
            )
            cached_y_rows = y_rows
        cached_model.load_state_dict(state, strict=False)
        cached_model.eval()
        return cached_model

    rows: List[Dict[str, object]] = []
    for cand in candidates:
        t0 = time.perf_counter()
        model = _get_model_for_ckpt(cand.path)
        full_m, proxy_m, unseen_m = _evaluate_candidate(
            model=model,
            loader=loader,
            schedule=schedule,
            device=device,
            proxy_set=proxy_set,
            full_meter=full_meter,
            proxy_meter=proxy_meter,
            unseen_meter=unseen_meter,
            num_sample_steps=int(args.val_sample_steps),
            prediction=str(args.prediction).strip().lower(),
            infer_t=int(args.infer_t),
            amp_dtype=amp_dtype,
            seed=int(args.seed),
            proxy_mask_cpu=proxy_mask_cpu,
        )
        elapsed = time.perf_counter() - t0
        full_score = masked_selection_score(
            full_m,
            w_psnr=float(args.best_psnr_weight),
            w_ssim=float(args.best_ssim_weight),
            w_fid=float(args.best_fid_weight),
            w_hicrep=float(args.best_hicrep_weight),
        )
        rows.append(
            {
                "step": cand.step,
                "source": cand.source,
                "checkpoint": cand.path,
                "eval_time_s": f"{elapsed:.2f}",
                "full_hicrep_raw": full_m.get("hicrep_masked", float("nan")),
                "full_ssim_raw": full_m.get("ssim_masked", float("nan")),
                "full_fid_raw": full_m.get("fid_masked", float("nan")),
                "full_psnr_raw": full_m.get("psnr_masked", float("nan")),
                "full_score_raw": full_score,
                "full_hicrep": _fmt4(full_m.get("hicrep_masked", float("nan"))),
                "full_ssim": _fmt4(full_m.get("ssim_masked", float("nan"))),
                "full_fid": _fmt4(full_m.get("fid_masked", float("nan"))),
                "full_psnr": _fmt4(full_m.get("psnr_masked", float("nan"))),
                "full_score": _fmt4(full_score),
                "unseen_hicrep": _fmt4(unseen_m.get("hicrep_masked", float("nan"))),
                "unseen_ssim": _fmt4(unseen_m.get("ssim_masked", float("nan"))),
                "unseen_fid": _fmt4(unseen_m.get("fid_masked", float("nan"))),
                "unseen_psnr": _fmt4(unseen_m.get("psnr_masked", float("nan"))),
                "proxy_hicrep": _fmt4(proxy_m.get("hicrep_masked", float("nan"))),
                "proxy_ssim": _fmt4(proxy_m.get("ssim_masked", float("nan"))),
                "proxy_fid": _fmt4(proxy_m.get("fid_masked", float("nan"))),
                "proxy_psnr": _fmt4(proxy_m.get("psnr_masked", float("nan"))),
            }
        )
        write_log(
            f"  step={cand.step:<7} [{cand.source}] | "
            f"Full(HiCRep={rows[-1]['full_hicrep']}, SSIM={rows[-1]['full_ssim']}, "
            f"FID={rows[-1]['full_fid']}, PSNR={rows[-1]['full_psnr']}) | "
            f"Unseen(HiCRep={rows[-1]['unseen_hicrep']}, FID={rows[-1]['unseen_fid']}) | "
            f"{elapsed:.1f}s",
            log_path,
        )

    win_idx, front_steps = _pick_winner(rows, args)
    for i, r in enumerate(rows):
        r["selected"] = "1" if i == win_idx else "0"
    if os.path.isfile(ranking_csv):
        os.remove(ranking_csv)
    for r in rows:
        append_csv_row(ranking_csv, r, RANKING_FIELDS)

    winner = rows[win_idx]
    win_model = _get_model_for_ckpt(str(winner["checkpoint"]))
    group_rows = _evaluate_by_group(
        model=win_model,
        loader=loader,
        val_paths=val_ds.image_paths,
        schedule=schedule,
        device=device,
        num_sample_steps=int(args.val_sample_steps),
        prediction=str(args.prediction).strip().lower(),
        infer_t=int(args.infer_t),
        amp_dtype=amp_dtype,
        seed=int(args.seed),
    )
    if os.path.isfile(group_csv):
        os.remove(group_csv)
    for dataset, chrom, cnt, gm in group_rows:
        append_csv_row(
            group_csv,
            {
                "dataset": dataset,
                "chromosome": chrom,
                "n": cnt,
                "hicrep": _fmt4(gm.get("hicrep_masked", float("nan"))),
                "ssim": _fmt4(gm.get("ssim_masked", float("nan"))),
                "fid": _fmt4(gm.get("fid_masked", float("nan"))),
                "psnr": _fmt4(gm.get("psnr_masked", float("nan"))),
            },
            GROUP_FIELDS,
        )

    if bool(args.promote):
        best_path = os.path.join(args.checkpoint_dir, "best_model.pt")
        win_path = str(winner["checkpoint"])
        if os.path.abspath(win_path) != os.path.abspath(best_path):
            if os.path.isfile(best_path):
                backup_path = os.path.join(args.checkpoint_dir, "best_model_proxy.pt")
                shutil.copyfile(best_path, backup_path)
            shutil.copyfile(win_path, best_path)
            write_log(f"Promoted step={winner['step']} ({win_path}) -> {best_path}", log_path)
        else:
            write_log(f"Confirmed existing {best_path} (step={winner['step']}) on 100% val", log_path)

    write_log(
        f"Winner | step={winner['step']} | front={front_steps} | "
        f"Full(HiCRep={winner['full_hicrep']}, SSIM={winner['full_ssim']}, "
        f"FID={winner['full_fid']}, PSNR={winner['full_psnr']}) | "
        f"Proxy(HiCRep={winner['proxy_hicrep']}) vs Unseen(HiCRep={winner['unseen_hicrep']}) | "
        f"ranking={ranking_csv} | by_group={group_csv}",
        log_path,
    )


if __name__ == "__main__":
    main()
