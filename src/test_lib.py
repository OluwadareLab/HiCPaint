from __future__ import annotations

import argparse
import contextlib
import os
import re
from collections import defaultdict
from dataclasses import dataclass
from typing import Dict, Iterator, List, Optional, Sequence, Tuple

import matplotlib.pyplot as plt
import numpy as np
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

from src.configs import DEFAULT_CONFIG_PATH, config_to_test_defaults, load_config
from src.data_loader.load_data import (
    MASK_PLACEMENTS,
    CustomDataset,
    dataloader_worker_init,
)
from src.metric import MetricAccumulator, SharedMetricExtractor
from src.model import DiffusionTransformer
from src.utils import (
    DiffusionSchedule,
    append_csv_row,
    compile_dit_stages as _compile_dit_stages,
    enable_fast_cuda as _enable_fast_cuda,
    prepare_batch as _prepare_batch,
    resolve_device as _resolve_device,
    select_fixed_indices,
    write_log,
)


METRIC_FIELDS = [
    "organism",
    "data_sample",
    "chromosome",
    "level",
    "n",
    "psnr_masked",
    "ssim_masked",
    "fid_masked",
    "hicrep_masked",
]

_CHR_PART = r"chr(?:\d+[LR]?|X|Y|Z|W|M|MT)"
_CHR_RE = re.compile(rf"(?:^|/)({_CHR_PART})(?:/|$)", re.IGNORECASE)
_CHR_FULL_RE = re.compile(_CHR_PART, re.IGNORECASE)
_CHR_SORT_RE = re.compile(r"^chr(\d+)([LR]?)|^chr(X|Y|Z|W|M|MT)$", re.IGNORECASE)
# Drop duration suffix: dmso_control_30m -> dmso_control, dtag_v1_60m -> dtag_v1
_DURATION_RE = re.compile(r"_\d+m$", re.IGNORECASE)


def _chromosome_from_path(path: str) -> str:
    m = _CHR_RE.search(str(path).replace("\\", "/"))
    return m.group(1) if m else "unknown"


def _dataset_from_path(path: str) -> str:
    parts = str(path).replace("\\", "/").split("/")
    raw = "unknown"
    for i, part in enumerate(parts):
        if _CHR_FULL_RE.fullmatch(part):
            raw = parts[i - 1] if i > 0 else "unknown"
            break
    return _DURATION_RE.sub("", raw)


def _organism_from_path(path: str) -> str:
    """Organism folder two levels above ``chr*`` (fallback: 2nd dot-field of dataset)."""
    parts = str(path).replace("\\", "/").split("/")
    for i, part in enumerate(parts):
        if _CHR_FULL_RE.fullmatch(part):
            if i >= 2 and parts[i - 2] and not parts[i - 2].isdigit():
                return parts[i - 2]
            ds_name = _DURATION_RE.sub("", parts[i - 1]) if i > 0 else ""
            dot_parts = ds_name.split(".")
            if len(dot_parts) >= 2 and dot_parts[1]:
                return dot_parts[1]
            return "unknown"
    return "unknown"


def _labels_from_path(path: str) -> Tuple[str, str]:
    return _dataset_from_path(path), _chromosome_from_path(path)


def _hierarchy_labels_from_path(path: str) -> Tuple[str, str, str]:
    return (
        _organism_from_path(path),
        _dataset_from_path(path),
        _chromosome_from_path(path),
    )


def _chr_sort_key(name: str) -> Tuple[int, int, str, str]:
    m = _CHR_SORT_RE.fullmatch(name)
    if not m:
        return (1, 0, "", name)
    if m.group(1) is not None:
        return (0, int(m.group(1)), (m.group(2) or "").upper(), name)
    tok = m.group(3).upper()
    order = {"X": 100, "Y": 101, "Z": 102, "W": 103, "M": 104, "MT": 104}
    return (0, order.get(tok, 199), "", name)


def _group_sort_key(key: Tuple[str, str]) -> Tuple[str, Tuple[int, int, str, str]]:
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


def group_indices_by_hierarchy(
    paths: Sequence[str],
) -> Dict[str, Dict[str, Dict[str, List[int]]]]:
    """Nested ``organism -> data_sample -> chromosome -> [indices]`` mapping."""
    tree: Dict[str, Dict[str, Dict[str, List[int]]]] = defaultdict(
        lambda: defaultdict(lambda: defaultdict(list))
    )
    for i, path in enumerate(paths):
        org, sample, chrom = _hierarchy_labels_from_path(path)
        tree[org][sample][chrom].append(i)
    return {
        org: {
            sample: {
                chrom: tree[org][sample][chrom]
                for chrom in sorted(tree[org][sample].keys(), key=_chr_sort_key)
            }
            for sample in sorted(tree[org].keys())
        }
        for org in sorted(tree.keys())
    }


def parse_args(argv: Optional[list[str]] = None) -> argparse.Namespace:
    pre = argparse.ArgumentParser(add_help=False)
    pre.add_argument("--config", type=str, default=str(DEFAULT_CONFIG_PATH))
    pre.add_argument("--out-folder-name", type=str, default=None)
    pre_args, _ = pre.parse_known_args(argv)
    d = config_to_test_defaults(
        load_config(pre_args.config, out_folder_name=pre_args.out_folder_name)
    )

    p = argparse.ArgumentParser(
        description="Blind inpainting inference (settings from config by default)."
    )
    p.add_argument("--config", type=str, default=str(DEFAULT_CONFIG_PATH))
    p.add_argument(
        "--out-folder-name",
        type=str,
        default=d["out_folder_name"],
        help="Optional subfolder under dir.output for all run outputs.",
    )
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
        default=d["max_zero_frac"],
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
        use_structure=args.use_structure,
        ffc_use_fourier=args.ffc_use_fourier,
        use_ffc_skip=args.use_ffc_skip,
        use_diag_dist=args.use_diag_dist,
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
    organism: str,
    data_sample: str,
    chromosome: str,
    level: str,
    n: int,
    metrics: Dict[str, float],
) -> Dict[str, object]:
    row: Dict[str, object] = {
        "organism": organism,
        "data_sample": data_sample,
        "chromosome": chromosome,
        "level": level,
        "n": int(n),
    }
    for k in METRIC_FIELDS:
        if k in row:
            continue
        row[k] = f"{float(metrics.get(k, float('nan'))):.4f}"
    return row


@dataclass(frozen=True)
class _BatchMeta:
    organism: str
    data_sample: str
    chromosome: str
    indices: List[int]
    is_last_batch_of_chr: bool
    is_last_chr_of_sample: bool
    is_last_sample_of_org: bool


class _GroupedBatchSampler:
    """Yields batches in ``organism -> data_sample -> chromosome`` order without crossing boundaries."""

    def __init__(
        self,
        hierarchy: Dict[str, Dict[str, Dict[str, List[int]]]],
        batch_size: int,
    ) -> None:
        self.batch_meta: List[_BatchMeta] = []
        bs = max(1, int(batch_size))
        for org, samples in hierarchy.items():
            sample_names = list(samples.keys())
            for s_idx, sample in enumerate(sample_names):
                is_last_sample = s_idx == len(sample_names) - 1
                chroms = samples[sample]
                chrom_names = list(chroms.keys())
                for c_idx, chrom in enumerate(chrom_names):
                    is_last_chr = c_idx == len(chrom_names) - 1
                    idxs = chroms[chrom]
                    for start in range(0, len(idxs), bs):
                        chunk = idxs[start : start + bs]
                        is_last_batch = start + bs >= len(idxs)
                        self.batch_meta.append(
                            _BatchMeta(
                                organism=org,
                                data_sample=sample,
                                chromosome=chrom,
                                indices=chunk,
                                is_last_batch_of_chr=is_last_batch,
                                is_last_chr_of_sample=is_last_batch and is_last_chr,
                                is_last_sample_of_org=(
                                    is_last_batch and is_last_chr and is_last_sample
                                ),
                            )
                        )

    def __iter__(self) -> Iterator[List[int]]:
        for meta in self.batch_meta:
            yield meta.indices

    def __len__(self) -> int:
        return len(self.batch_meta)


def _save_sample_viz(
    dataset: str,
    gt: np.ndarray,
    masked: np.ndarray,
    pred: np.ndarray,
    out_path: str,
) -> None:
    parent = os.path.dirname(out_path)
    if parent:
        os.makedirs(parent, exist_ok=True)
    fig, axes = plt.subplots(1, 3, figsize=(9, 3), squeeze=False)
    panels = [(gt, "GT"), (masked, "Masked"), (pred, "Predicted")]
    for col, (arr, title) in enumerate(panels):
        ax = axes[0, col]
        ax.imshow(arr, cmap="Reds", vmin=0.0, vmax=1.0, origin="upper")
        ax.set_xticks([])
        ax.set_yticks([])
        ax.set_title(title)
    fig.suptitle(dataset, fontsize=10)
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

    hierarchy_all = group_indices_by_hierarchy(ds.image_paths)
    by_group = {
        (sample, chrom): idxs
        for samples in hierarchy_all.values()
        for sample, chroms in samples.items()
        for chrom, idxs in chroms.items()
    }
    write_log(
        "organisms="
        + str(len(hierarchy_all))
        + " groups="
        + str(len(by_group))
        + " "
        + " ".join(f"{d}/{c}={len(idxs)}" for (d, c), idxs in by_group.items()),
        log_path,
        also_print=False,
    )

    if int(args.num_samples) <= 0:
        indices = list(range(n_all))
        n = n_all
    else:
        n = min(int(args.num_samples), n_all)
        rng = np.random.default_rng(args.seed)
        indices = sorted(rng.choice(n_all, size=n, replace=False).tolist())
    index_set = set(int(i) for i in indices)

    hierarchy: Dict[str, Dict[str, Dict[str, List[int]]]] = {}
    for org, samples in hierarchy_all.items():
        org_samples: Dict[str, Dict[str, List[int]]] = {}
        for sample, chroms in samples.items():
            s_chroms: Dict[str, List[int]] = {}
            for chrom, idxs in chroms.items():
                eligible = [i for i in idxs if i in index_set]
                if eligible:
                    s_chroms[chrom] = eligible
            if s_chroms:
                org_samples[sample] = s_chroms
        if org_samples:
            hierarchy[org] = org_samples

    viz_per_chr = max(0, int(args.viz_per_chromosome))
    viz_by_group: Dict[Tuple[str, str, str], List[int]] = {}
    for org, samples in hierarchy.items():
        for sample, chroms in samples.items():
            for chrom, eligible in chroms.items():
                key = (org, sample, chrom)
                if not eligible or viz_per_chr <= 0:
                    viz_by_group[key] = []
                    continue
                # Seed offset per org×sample×chr so picks stay fixed but independent.
                group_seed = int(args.seed) + sum(
                    ord(ch) for ch in f"{org}/{sample}/{chrom}"
                )
                local = select_fixed_indices(len(eligible), viz_per_chr, group_seed)
                viz_by_group[key] = [eligible[j] for j in local]
    viz_index_set = {i for idxs in viz_by_group.values() for i in idxs}
    write_log(
        f"organisms={len(hierarchy)} groups={sum(len(c) for s in hierarchy.values() for c in s.values())} "
        f"dataset_size={n_all} num_samples={n} viz_images={len(viz_index_set)}",
        log_path,
    )
    write_log(
        "viz="
        + " ".join(
            f"{o}/{s}/{c}:{idxs}" for (o, s, c), idxs in viz_by_group.items()
        ),
        log_path,
        also_print=False,
    )

    model = load_model(args, device)
    schedule = DiffusionSchedule(num_timesteps=args.num_timesteps).to(device)
    prediction = str(args.prediction).strip().lower()
    infer_t = int(args.infer_t)

    # One shared GPU InceptionV3 + 4 lightweight CPU accumulators (no per-group GPU copies).
    extractor = SharedMetricExtractor().to(device)
    extractor.eval()
    chr_acc = MetricAccumulator()
    sample_acc = MetricAccumulator()
    org_acc = MetricAccumulator()
    overall_acc = MetricAccumulator()

    viz_cache: Dict[int, Tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
    viz_stem = os.path.splitext(args.viz_name)[0] or "inference_grid"
    viz_saved_count = 0
    if os.path.isfile(metrics_csv):
        os.remove(metrics_csv)

    def _record(
        organism: str,
        data_sample: str,
        chromosome: str,
        level: str,
        count: int,
        metrics: Dict[str, float],
        also_print: bool = False,
    ) -> None:
        append_csv_row(
            metrics_csv,
            _metrics_row(organism, data_sample, chromosome, level, count, metrics),
            METRIC_FIELDS,
        )
        write_log(
            f"[{level}] {organism}/{data_sample}/{chromosome} n={count} "
            f"psnr_masked={metrics.get('psnr_masked', float('nan')):.4f} "
            f"ssim_masked={metrics.get('ssim_masked', float('nan')):.4f} "
            f"fid_masked={metrics.get('fid_masked', float('nan')):.4f} "
            f"hicrep_masked={metrics.get('hicrep_masked', float('nan')):.4f}",
            log_path,
            also_print=also_print,
        )

    batch_size = min(max(1, int(args.batch_size)), n)
    batch_sampler = _GroupedBatchSampler(hierarchy, batch_size=batch_size)
    num_workers = min(int(args.num_workers), 4)
    loader_kwargs: Dict[str, object] = {
        "batch_sampler": batch_sampler,
        "num_workers": num_workers,
        "pin_memory": (device.type == "cuda"),
    }
    if num_workers > 0:
        loader_kwargs["persistent_workers"] = True
        loader_kwargs["prefetch_factor"] = 4
        loader_kwargs["worker_init_fn"] = dataloader_worker_init
    loader = DataLoader(ds, **loader_kwargs)

    pbar = tqdm(
        zip(batch_sampler.batch_meta, loader),
        total=len(batch_sampler),
        desc=f"infer[{args.split}]",
        dynamic_ncols=True,
    )
    for meta, batch in pbar:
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

        chr_acc.update(extractor.extract(pred, gt, mask))

        if args.save_npy:
            gt_all = gt[:, 0].detach().cpu().numpy()
            masked_all = masked[:, 0].detach().cpu().numpy()
            pred_all = pred[:, 0].detach().cpu().numpy()
            for pos, idx in enumerate(meta.indices):
                idx = int(idx)
                gt_np, masked_np, pred_np = gt_all[pos], masked_all[pos], pred_all[pos]
                np.save(os.path.join(matrix_dir, f"pred_{idx:05d}.npy"), pred_np)
                np.save(os.path.join(matrix_dir, f"gt_{idx:05d}.npy"), gt_np)
                np.save(os.path.join(matrix_dir, f"masked_{idx:05d}.npy"), masked_np)
                if idx in viz_index_set:
                    viz_cache[idx] = (gt_np, masked_np, pred_np)
        else:
            for pos, idx in enumerate(meta.indices):
                idx = int(idx)
                if idx in viz_index_set:
                    viz_cache[idx] = (
                        gt[pos, 0].detach().cpu().numpy(),
                        masked[pos, 0].detach().cpu().numpy(),
                        pred[pos, 0].detach().cpu().numpy(),
                    )

        if meta.is_last_batch_of_chr:
            _record(
                meta.organism,
                meta.data_sample,
                meta.chromosome,
                "chromosome",
                chr_acc.count,
                chr_acc.compute(),
            )
            sample_acc.merge(chr_acc)
            chr_acc.reset()

            v_idxs = viz_by_group.get(
                (meta.organism, meta.data_sample, meta.chromosome), []
            )
            for v_pos, idx in enumerate(v_idxs):
                if idx not in viz_cache:
                    continue
                gt_np, masked_np, pred_np = viz_cache.pop(idx)
                suffix = "" if len(v_idxs) == 1 else f"_{v_pos}"
                out_fig = os.path.join(
                    viz_dir,
                    f"{viz_stem}_{meta.organism}_{meta.data_sample}_{meta.chromosome}{suffix}.png",
                )
                _save_sample_viz(
                    dataset=meta.data_sample,
                    gt=gt_np,
                    masked=masked_np,
                    pred=pred_np,
                    out_path=out_fig,
                )
                viz_saved_count += 1

        if meta.is_last_chr_of_sample:
            _record(
                meta.organism,
                meta.data_sample,
                "all",
                "sample_avg",
                sample_acc.count,
                sample_acc.compute(),
            )
            org_acc.merge(sample_acc)
            sample_acc.reset()

        if meta.is_last_sample_of_org:
            _record(
                meta.organism,
                "all",
                "all",
                "organism_avg",
                org_acc.count,
                org_acc.compute(),
            )
            overall_acc.merge(org_acc)
            org_acc.reset()

    _record(
        "all",
        "all",
        "all",
        "overall_avg",
        overall_acc.count,
        overall_acc.compute(),
        also_print=True,
    )
    if viz_saved_count > 0:
        write_log(f"saved {viz_saved_count} viz -> {viz_dir}", log_path)
    write_log(f"metrics -> {metrics_csv}", log_path)

    if args.save_npy:
        write_log(f"saved matrices -> {matrix_dir}", log_path)


def main(argv: Optional[list[str]] = None) -> None:
    args = parse_args(argv)
    run_inference(args)


if __name__ == "__main__":
    main()
