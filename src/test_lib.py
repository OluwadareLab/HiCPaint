from __future__ import annotations

import argparse
import contextlib
import os
import re
from collections import defaultdict
from typing import Dict, List, Optional, Sequence, Tuple

import matplotlib.pyplot as plt
import numpy as np
import torch
from torch.utils.data import Subset
from tqdm import tqdm

from src.configs import DEFAULT_CONFIG_PATH, config_to_test_defaults, load_config
from src.data_loader.load_data import MASK_PLACEMENTS, CustomDataset
from src.metric import ValImageMetrics
from src.model import DiffusionTransformer
from src.utils import (
    DiffusionSchedule,
    append_csv_row,
    compile_dit_stages as _compile_dit_stages,
    enable_fast_cuda as _enable_fast_cuda,
    make_dataloader as _make_dataloader,
    prepare_batch as _prepare_batch,
    resolve_device as _resolve_device,
    select_fixed_indices,
    write_log,
)


METRIC_FIELDS = [
    "dataset",
    "chromosome",
    "n",
    "psnr_masked",
    "ssim_masked",
    "fid_masked",
    "hicrep_masked",
]

_CHR_RE = re.compile(r"(?:^|/)(chr(?:\d+|X|Y|M|MT))(?:/|$)", re.IGNORECASE)
# Drop duration suffix: dmso_control_30m -> dmso_control, dtag_v1_60m -> dtag_v1
_DURATION_RE = re.compile(r"_\d+m$", re.IGNORECASE)


def _chromosome_from_path(path: str) -> str:
    m = _CHR_RE.search(str(path).replace("\\", "/"))
    return m.group(1) if m else "unknown"


def _dataset_from_path(path: str) -> str:
    """Experiment folder above ``chr*``, without duration suffix (``_30m`` / ``_60m``)."""
    parts = str(path).replace("\\", "/").split("/")
    raw = "unknown"
    for i, part in enumerate(parts):
        if re.fullmatch(r"chr(?:\d+|X|Y|M|MT)", part, flags=re.IGNORECASE):
            raw = parts[i - 1] if i > 0 else "unknown"
            break
    return _DURATION_RE.sub("", raw)


def _labels_from_path(path: str) -> Tuple[str, str]:
    return _dataset_from_path(path), _chromosome_from_path(path)


def _chr_sort_key(name: str) -> Tuple[int, int, str]:
    m = re.fullmatch(r"chr(\d+|X|Y|M|MT)", name, flags=re.IGNORECASE)
    if not m:
        return (1, 0, name)
    tok = m.group(1).upper()
    if tok.isdigit():
        return (0, int(tok), name)
    order = {"X": 23, "Y": 24, "M": 25, "MT": 25}
    return (0, order.get(tok, 99), name)


def _group_sort_key(key: Tuple[str, str]) -> Tuple[str, Tuple[int, int, str]]:
    dataset, chrom = key
    return (dataset, _chr_sort_key(chrom))


def group_indices_by_dataset_chromosome(
    paths: Sequence[str],
) -> Dict[Tuple[str, str], List[int]]:
    groups: Dict[Tuple[str, str], List[int]] = defaultdict(list)
    for i, path in enumerate(paths):
        groups[_labels_from_path(path)].append(i)
    return {
        key: groups[key]
        for key in sorted(groups.keys(), key=_group_sort_key)
    }


def group_indices_by_chromosome(paths: Sequence[str]) -> Dict[str, List[int]]:
    groups: Dict[str, List[int]] = defaultdict(list)
    for i, path in enumerate(paths):
        groups[_chromosome_from_path(path)].append(i)
    return {
        chrom: groups[chrom]
        for chrom in sorted(groups.keys(), key=_chr_sort_key)
    }


def parse_args(argv: Optional[list[str]] = None) -> argparse.Namespace:
    pre = argparse.ArgumentParser(add_help=False)
    pre.add_argument("--config", type=str, default=str(DEFAULT_CONFIG_PATH))
    pre_args, _ = pre.parse_known_args(argv)
    d = config_to_test_defaults(load_config(pre_args.config))

    p = argparse.ArgumentParser(
        description="Blind inpainting inference (settings from config by default)."
    )
    p.add_argument("--config", type=str, default=str(DEFAULT_CONFIG_PATH))
    p.add_argument("--checkpoint", type=str, default=d["checkpoint"])
    p.add_argument("--dataset-dict", type=str, default=d["dataset_dict"])
    p.add_argument(
        "--train-records",
        type=str,
        default=d["train_records"],
        help="Exclusive train record file from config.",
    )
    p.add_argument(
        "--val-records",
        type=str,
        default=d["val_records"],
        help="Exclusive val record file from config.",
    )
    p.add_argument(
        "--test-records",
        type=str,
        default=d["test_records"],
        help="Exclusive test record file from config.",
    )
    p.add_argument(
        "--record-file",
        type=str,
        default=None,
        help="Override record list; default = config file.{split}_records.",
    )
    p.add_argument("--img-dir", type=str, default=d["img_dir"])
    p.add_argument("--output-dir", type=str, default=d["output_dir"])
    p.add_argument("--device", type=str, default=d["device"])
    p.add_argument("--split", type=str, default=d["split"], choices=("train", "val", "test"))
    p.add_argument("--batch-size", type=int, default=d["batch_size"])
    p.add_argument("--num-workers", type=int, default=d["num_workers"])
    p.add_argument("--cache-features", action=argparse.BooleanOptionalAction, default=d["cache_features"])
    p.add_argument("--cache-dir", type=str, default=d["cache_dir"])
    p.add_argument(
        "--use-compile",
        action=argparse.BooleanOptionalAction,
        default=d["use_compile"],
        help="Enable torch.compile on DiT stages for faster CUDA inference.",
    )
    p.add_argument(
        "--require-cuda",
        action="store_true",
        default=False,
        help="Fail instead of falling back to CPU when CUDA is requested but unavailable.",
    )
    p.add_argument(
        "--num-samples",
        type=int,
        default=d["num_samples"],
        help="Maps to inpaint; 0 = entire split (after subset_fraction).",
    )
    p.add_argument("--seed", type=int, default=d["seed"])
    p.add_argument("--mask-size", type=int, default=d["mask_size"])
    p.add_argument(
        "--mask-placement", choices=MASK_PLACEMENTS, default=d["mask_placement"]
    )
    p.add_argument("--subset-fraction", type=float, default=d["subset_fraction"])
    p.add_argument(
        "--max-zero-frac",
        type=float,
        default=0.5,
        help="Drop maps with zero fraction > MAX_ZERO_FRAC (default 0.5; >= 1.0 disables).",
    )
    p.add_argument(
        "--filter-sparse",
        "--filter-test-sparse",
        dest="max_zero_frac",
        action="store_const",
        const=0.5,
        help="Enable sparsity filtering (drop maps with zero fraction > 0.5).",
    )
    p.add_argument(
        "--no-filter",
        "--no-filter-sparse",
        "--no-filter-test-sparse",
        dest="max_zero_frac",
        action="store_const",
        const=1.0,
        help="Disable sparsity filtering (keep all samples).",
    )
    p.add_argument("--image-size", type=int, default=d["image_size"])
    p.add_argument("--patch-size", type=int, default=d["patch_size"])
    p.add_argument("--hidden-size", type=int, default=d["hidden_size"])
    p.add_argument("--depth", type=int, default=d["depth"])
    p.add_argument("--structure-depth", type=int, default=d["structure_depth"])
    p.add_argument("--num-heads", type=int, default=d["num_heads"])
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
    p.add_argument("--num-timesteps", type=int, default=d["num_timesteps"])
    p.add_argument(
        "--prediction",
        type=str,
        default=d["prediction"],
        choices=("x0", "eps"),
    )
    p.add_argument(
        "--infer-t",
        type=int,
        default=d["infer_t"],
        help="One-step infer timestep; <0 means T-1.",
    )
    p.add_argument(
        "--sample-steps",
        type=int,
        default=d["sample_steps"],
        help="1 uses existing one-step inpaint; >1 uses multi-step DDIM.",
    )
    p.add_argument("--learn-sigma", action="store_true", default=d["learn_sigma"])
    p.add_argument("--no-learn-sigma", action="store_false", dest="learn_sigma")
    p.add_argument(
        "--save-npy",
        action=argparse.BooleanOptionalAction,
        default=d["save_npy"],
        help="Save predicted matrices as .npy (default from config; off for now).",
    )
    p.add_argument(
        "--viz-per-chromosome",
        type=int,
        default=d["viz_per_chromosome"],
        help="Random-but-fixed viz rows per dataset×chromosome group.",
    )
    p.add_argument("--viz-name", type=str, default=d["viz_name"])
    args = p.parse_args(argv)
    if not args.record_file:
        split_records = {
            "train": args.train_records,
            "val": args.val_records,
            "test": args.test_records,
        }
        args.record_file = split_records[args.split] or f"{args.dataset_dict}.{args.split}"
    return args


def load_model(args: argparse.Namespace, device: torch.device) -> DiffusionTransformer:
    ckpt = torch.load(args.checkpoint, map_location="cpu")
    if isinstance(ckpt, dict) and ckpt.get("ema_model") is not None:
        state = ckpt["ema_model"]
    elif isinstance(ckpt, dict) and "model" in ckpt:
        state = ckpt["model"]
    else:
        state = ckpt
    # LabelEmbedder is num_classes + 1 when trained with class_dropout_prob > 0.
    num_classes = 1
    y_key = "y_embedder.embedding_table.weight"
    y_rows = int(state[y_key].shape[0]) if y_key in state else num_classes
    class_dropout_prob = 0.1 if y_rows > num_classes else 0.0
    model = DiffusionTransformer(
        img_size=args.image_size,
        patch_size=args.patch_size,
        in_channels=3,
        hidden_size=args.hidden_size,
        depth=args.depth,
        num_heads=args.num_heads,
        class_dropout_prob=class_dropout_prob,
        num_classes=num_classes,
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
    state = {
        k: v
        for k, v in state.items()
        if k not in ("pos_embed", "structure_pos_embed")
    }
    model.load_state_dict(state, strict=False)
    model.eval()
    if device.type == "cuda" and bool(getattr(args, "use_compile", False)):
        _compile_dit_stages(model)
    return model


def _metrics_row(
    dataset: str,
    chromosome: str,
    n: int,
    metrics: Dict[str, float],
) -> Dict[str, object]:
    row: Dict[str, object] = {
        "dataset": dataset,
        "chromosome": chromosome,
        "n": int(n),
    }
    for k in METRIC_FIELDS:
        if k in ("dataset", "chromosome", "n"):
            continue
        row[k] = f"{float(metrics.get(k, float('nan'))):.4f}"
    return row


def _save_sample_viz(
    dataset: str,
    chrom: str,
    idx: int,
    gt: np.ndarray,
    masked: np.ndarray,
    pred: np.ndarray,
    out_path: str,
    split: str,
    prediction: str,
    infer_t: int,
) -> None:
    parent = os.path.dirname(out_path)
    if parent:
        os.makedirs(parent, exist_ok=True)
    fig, axes = plt.subplots(1, 3, figsize=(9, 3), squeeze=False)
    panels = [(gt, "gt"), (masked, "masked"), (pred, "predicted")]
    for col, (arr, title) in enumerate(panels):
        ax = axes[0, col]
        ax.imshow(arr, cmap="Reds", vmin=0.0, vmax=1.0, origin="upper")
        ax.set_xticks([])
        ax.set_yticks([])
        ax.set_title(title)
        if col == 0:
            ax.set_ylabel(f"idx={idx}", fontsize=9)
    fig.suptitle(
        f"Blind inpaint [{split}/{dataset}/{chrom}]  "
        f"prediction={prediction} infer_t={infer_t}",
        fontsize=11,
    )
    fig.tight_layout()
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


@torch.inference_mode()
def run_inference(args: argparse.Namespace) -> None:
    device = _resolve_device(args.device, require_cuda=bool(args.require_cuda))
    _enable_fast_cuda(device)
    use_bf16 = device.type == "cuda" and torch.cuda.is_bf16_supported()
    ac = (
        torch.amp.autocast("cuda", dtype=torch.bfloat16)
        if use_bf16
        else contextlib.nullcontext()
    )
    os.makedirs(args.output_dir, exist_ok=True)
    viz_dir = os.path.join(args.output_dir, "viz")
    os.makedirs(viz_dir, exist_ok=True)
    matrix_dir = os.path.join(args.output_dir, "matrices")
    if args.save_npy:
        os.makedirs(matrix_dir, exist_ok=True)

    log_path = os.path.join(args.output_dir, "inference.log")
    metrics_csv = os.path.join(args.output_dir, "inference_metrics.csv")
    max_zero_frac = float(args.max_zero_frac)
    if not (0.0 <= max_zero_frac <= 1.0):
        raise ValueError(f"max_zero_frac must be in [0, 1], got {max_zero_frac}")
    sparse_desc = (
        f"max_zero_frac={max_zero_frac:g}" if max_zero_frac < 1.0 else "sparse=all"
    )
    write_log(
        f"device={device} checkpoint={args.checkpoint} split={args.split} "
        f"prediction={args.prediction} infer_t={args.infer_t} "
        f"subset_fraction={args.subset_fraction} {sparse_desc} "
        f"mask_placement={args.mask_placement} "
        f"viz_per_chromosome={args.viz_per_chromosome} "
        f"save_npy={int(bool(args.save_npy))}",
        log_path,
    )

    cache_dir = (
        str(args.cache_dir or "").strip()
        or (os.path.join(args.img_dir, ".hicpaint_cache") if args.img_dir else None)
        if bool(args.cache_features)
        else None
    )
    ds = CustomDataset(
        record_file=args.record_file,
        img_dir=args.img_dir,
    ).get_dataset(
        mask_size=args.mask_size,
        mask_placement=args.mask_placement,
        image_size=args.image_size,
        seed=args.seed,
        deterministic_masks=True,
        subset_fraction=float(args.subset_fraction),
        max_zero_frac=max_zero_frac,
        cache_dir=cache_dir,
    )
    n_all = len(ds)
    if n_all <= 0:
        raise RuntimeError(f"No samples in {args.record_file} after subset_fraction")

    by_group = group_indices_by_dataset_chromosome(ds.image_paths)
    write_log(
        "groups "
        + " ".join(f"{d}/{c}={len(idxs)}" for (d, c), idxs in by_group.items()),
        log_path,
    )

    if int(args.num_samples) <= 0:
        indices = list(range(n_all))
        n = n_all
    else:
        n = min(int(args.num_samples), n_all)
        rng = np.random.default_rng(args.seed)
        indices = sorted(rng.choice(n_all, size=n, replace=False).tolist())
    index_set = set(int(i) for i in indices)

    viz_per_chr = max(0, int(args.viz_per_chromosome))
    viz_by_group: Dict[Tuple[str, str], List[int]] = {}
    for key, group_idxs in by_group.items():
        eligible = [i for i in group_idxs if i in index_set]
        if not eligible or viz_per_chr <= 0:
            viz_by_group[key] = []
            continue
        dataset, chrom = key
        # Seed offset per dataset×chr so picks stay fixed but independent.
        group_seed = int(args.seed) + sum(ord(ch) for ch in f"{dataset}/{chrom}")
        local = select_fixed_indices(len(eligible), viz_per_chr, group_seed)
        viz_by_group[key] = [eligible[j] for j in local]
    viz_index_set = {i for idxs in viz_by_group.values() for i in idxs}
    write_log(
        f"dataset_size={n_all} num_samples={n} "
        f"viz="
        + " ".join(f"{d}/{c}:{viz_by_group[(d, c)]}" for d, c in by_group),
        log_path,
    )

    model = load_model(args, device)
    schedule = DiffusionSchedule(num_timesteps=args.num_timesteps).to(device)
    prediction = str(args.prediction).strip().lower()
    infer_t = int(args.infer_t)

    overall_metrics = ValImageMetrics().to(device)
    overall_metrics.reset()
    group_metrics = {key: ValImageMetrics().to(device) for key in by_group}
    for meter in group_metrics.values():
        meter.reset()
    group_counts = {key: 0 for key in by_group}
    dataset_metrics: Dict[str, ValImageMetrics] = {}
    dataset_counts: Dict[str, int] = defaultdict(int)
    for dataset, _chrom in by_group:
        if dataset not in dataset_metrics:
            dataset_metrics[dataset] = ValImageMetrics().to(device)
            dataset_metrics[dataset].reset()
    viz_cache: Dict[int, Tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
    path_labels = [_labels_from_path(p) for p in ds.image_paths]
    batch_size = min(max(1, int(args.batch_size)), n)
    loader = _make_dataloader(
        dataset=Subset(ds, indices),
        batch_size=batch_size,
        shuffle=False,
        num_workers=min(int(args.num_workers), 4),
        drop_last=False,
        pin_memory=(device.type == "cuda"),
    )

    offset = 0
    for batch in tqdm(loader, desc=f"infer[{args.split}]"):
        gt, mask, masked, structure = _prepare_batch(batch, device)
        gt = gt.float()
        mask = mask.float()
        masked = masked.float()
        b = gt.shape[0]
        y = torch.zeros(b, dtype=torch.long, device=device)

        with ac:
            if int(args.sample_steps) > 1:
                pred = schedule.inpaint(
                    model,
                    mask=mask,
                    masked=masked,
                    y=y,
                    num_steps=int(args.sample_steps),
                    eta=0.0,
                    prediction=prediction,
                    structure=structure,
                ).float()
            else:
                pred = schedule.inpaint_onestep(
                    model,
                    mask=mask,
                    masked=masked,
                    y=y,
                    t_value=infer_t,
                    prediction=prediction,
                    structure=structure,
                ).float()

        overall_metrics.update(pred, gt, mask)
        batch_indices = indices[offset : offset + b]
        offset += b

        by_key_pos: Dict[Tuple[str, str], List[int]] = defaultdict(list)
        by_ds_pos: Dict[str, List[int]] = defaultdict(list)
        for pos, idx in enumerate(batch_indices):
            key = path_labels[int(idx)]
            by_key_pos[key].append(pos)
            by_ds_pos[key[0]].append(pos)

        for key, pos_list in by_key_pos.items():
            if key in group_metrics:
                sel = torch.tensor(pos_list, device=device, dtype=torch.long)
                group_metrics[key].update(pred[sel], gt[sel], mask[sel])
                group_counts[key] += len(pos_list)
        for ds_name, pos_list in by_ds_pos.items():
            if ds_name in dataset_metrics:
                sel = torch.tensor(pos_list, device=device, dtype=torch.long)
                dataset_metrics[ds_name].update(pred[sel], gt[sel], mask[sel])
                dataset_counts[ds_name] += len(pos_list)

        if args.save_npy:
            gt_all = gt[:, 0].detach().cpu().numpy()
            masked_all = masked[:, 0].detach().cpu().numpy()
            pred_all = pred[:, 0].detach().cpu().numpy()
            for pos, idx in enumerate(batch_indices):
                idx = int(idx)
                gt_np, masked_np, pred_np = gt_all[pos], masked_all[pos], pred_all[pos]
                np.save(os.path.join(matrix_dir, f"pred_{idx:05d}.npy"), pred_np)
                np.save(os.path.join(matrix_dir, f"gt_{idx:05d}.npy"), gt_np)
                np.save(os.path.join(matrix_dir, f"masked_{idx:05d}.npy"), masked_np)
                if idx in viz_index_set:
                    viz_cache[idx] = (gt_np, masked_np, pred_np)
        else:
            for pos, idx in enumerate(batch_indices):
                idx = int(idx)
                if idx in viz_index_set:
                    viz_cache[idx] = (
                        gt[pos, 0].detach().cpu().numpy(),
                        masked[pos, 0].detach().cpu().numpy(),
                        pred[pos, 0].detach().cpu().numpy(),
                    )

    if os.path.isfile(metrics_csv):
        os.remove(metrics_csv)

    def _log_metrics(label: str, count: int, metrics: Dict[str, float]) -> None:
        write_log(
            f"{label} n={count} "
            f"psnr_masked={metrics.get('psnr_masked', float('nan')):.4f} "
            f"ssim_masked={metrics.get('ssim_masked', float('nan')):.4f} "
            f"fid_masked={metrics.get('fid_masked', float('nan')):.4f} "
            f"hicrep_masked={metrics.get('hicrep_masked', float('nan')):.4f}",
            log_path,
        )

    for key in by_group:
        dataset, chrom = key
        metrics = group_metrics[key].compute()
        append_csv_row(
            metrics_csv,
            _metrics_row(dataset, chrom, group_counts[key], metrics),
            METRIC_FIELDS,
        )
        _log_metrics(f"{dataset}/{chrom}", group_counts[key], metrics)

    for dataset in sorted(dataset_metrics.keys()):
        metrics = dataset_metrics[dataset].compute()
        append_csv_row(
            metrics_csv,
            _metrics_row(dataset, "all", dataset_counts[dataset], metrics),
            METRIC_FIELDS,
        )
        _log_metrics(f"{dataset}/all", dataset_counts[dataset], metrics)

    all_metrics = overall_metrics.compute()
    append_csv_row(
        metrics_csv,
        _metrics_row("all", "all", n, all_metrics),
        METRIC_FIELDS,
    )
    _log_metrics("all/all", n, all_metrics)
    write_log(f"metrics -> {metrics_csv}", log_path)

    viz_stem = os.path.splitext(args.viz_name)[0] or "inference_grid"
    for key, vidxs in viz_by_group.items():
        dataset, chrom = key
        for idx in vidxs:
            if idx not in viz_cache:
                continue
            gt_np, masked_np, pred_np = viz_cache[idx]
            out_fig = os.path.join(
                viz_dir, f"{viz_stem}_{dataset}_{chrom}_idx{idx:05d}.png"
            )
            _save_sample_viz(
                dataset=dataset,
                chrom=chrom,
                idx=idx,
                gt=gt_np,
                masked=masked_np,
                pred=pred_np,
                out_path=out_fig,
                split=args.split,
                prediction=args.prediction,
                infer_t=args.infer_t,
            )
            write_log(f"saved viz -> {out_fig}", log_path)

    if args.save_npy:
        write_log(f"saved matrices -> {matrix_dir}", log_path)


def main(argv: Optional[list[str]] = None) -> None:
    args = parse_args(argv)
    run_inference(args)


if __name__ == "__main__":
    main()
