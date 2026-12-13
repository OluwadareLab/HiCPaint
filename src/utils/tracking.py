from __future__ import annotations

import csv
import math
import os
from typing import List, Mapping, Optional, Sequence, Tuple

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Dataset

_TRAIN_COLOR = "#1f77b4"
_VAL_COLOR = "#ff7f0e"


def append_csv_row(path: str, row: Mapping[str, object], fieldnames: Sequence[str]) -> None:
    """Append one CSV row; write header if the file does not exist yet."""
    parent = os.path.dirname(path)
    if parent:
        os.makedirs(parent, exist_ok=True)
    write_header = not os.path.isfile(path) or os.path.getsize(path) == 0
    with open(path, "a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(fieldnames))
        if write_header:
            writer.writeheader()
        writer.writerow({k: row.get(k, "") for k in fieldnames})


def plot_train_val_loss(
    epochs: Sequence[int],
    train_losses: Sequence[float],
    val_losses: Sequence[float],
    out_path: str,
) -> None:
    """Draw and save train vs val masked-MSE curves (same metric)."""
    parent = os.path.dirname(out_path)
    if parent:
        os.makedirs(parent, exist_ok=True)
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.plot(list(epochs), list(train_losses), label="train_mse", linewidth=2)
    ax.plot(list(epochs), list(val_losses), label="val_mse", linewidth=2)
    ax.set_xlabel("step")
    ax.set_ylabel("masked MSE")
    ax.set_title("Train vs Val Masked MSE")
    ax.legend()
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def _detect_middle_cut(
    finite_all: np.ndarray,
) -> Optional[Tuple[Tuple[float, float], Tuple[float, float]]]:
    """Return ``((lo_ylim), (hi_ylim))`` when an empty vertical gap dominates the span."""
    if finite_all.size < 2:
        return None
    ys = np.sort(finite_all)
    total_span = float(ys[-1] - ys[0])
    if total_span <= 1e-12:
        return None
    diffs = np.diff(ys)
    idx = int(np.argmax(diffs))
    max_gap = float(diffs[idx])
    lo_span = float(ys[idx] - ys[0])
    hi_span = float(ys[-1] - ys[idx + 1])
    if max_gap < 0.45 * total_span or max_gap <= 1.5 * max(lo_span, hi_span, 1e-12):
        return None
    lo_pad = min(
        0.12 * lo_span if lo_span > 1e-12 else 0.05 * max_gap,
        0.25 * max_gap,
    )
    hi_pad = min(
        0.12 * hi_span if hi_span > 1e-12 else 0.05 * max_gap,
        0.25 * max_gap,
    )
    return (
        (float(ys[0]) - lo_pad, float(ys[idx]) + lo_pad),
        (float(ys[idx + 1]) - hi_pad, float(ys[-1]) + hi_pad),
    )


def _padded_bounds(lo: float, hi: float, pad_frac: float = 0.15) -> Tuple[float, float]:
    span = hi - lo
    pad = pad_frac * span if span > 1e-12 else max(0.05 * abs(lo), 1e-5)
    return lo - pad, hi + pad


def _detect_zoom_region(
    ep: np.ndarray, tr: np.ndarray, va: np.ndarray
) -> Optional[Tuple[Tuple[float, float], Tuple[float, float]]]:
    """Return ``((x0, x1), (y0, y1))`` for an inset zoom when one band/tail is compressed."""
    tr_fin = tr[np.isfinite(tr)]
    va_fin = va[np.isfinite(va)]
    all_fin = np.concatenate([tr_fin, va_fin])
    if all_fin.size < 4 or ep.size < 2:
        return None
    all_lo, all_hi = float(np.min(all_fin)), float(np.max(all_fin))
    total_span = all_hi - all_lo
    if total_span <= 1e-12:
        return None

    x_lo, x_hi = float(np.min(ep)), float(np.max(ep))
    x_pad = 0.03 * max(x_hi - x_lo, 1.0)

    if tr_fin.size >= 2 and va_fin.size >= 2:
        tr_lo, tr_hi = float(np.min(tr_fin)), float(np.max(tr_fin))
        va_lo, va_hi = float(np.min(va_fin)), float(np.max(va_fin))
        tr_span = max(tr_hi - tr_lo, 1e-12)
        va_span = max(va_hi - va_lo, 1e-12)
        if tr_hi < va_hi and (
            tr_hi <= all_lo + 0.30 * total_span or va_span >= 4.0 * tr_span
        ):
            return (x_lo - x_pad, x_hi + x_pad), _padded_bounds(tr_lo, tr_hi)
        if va_hi < tr_hi and (
            va_hi <= all_lo + 0.30 * total_span or tr_span >= 4.0 * va_span
        ):
            return (x_lo - x_pad, x_hi + x_pad), _padded_bounds(va_lo, va_hi)

    if ep.size >= 4:
        mid = ep.size // 2
        tail = np.concatenate(
            [tr[mid:][np.isfinite(tr[mid:])], va[mid:][np.isfinite(va[mid:])]]
        )
        if tail.size >= 2:
            tail_lo, tail_hi = float(np.min(tail)), float(np.max(tail))
            tail_span = max(tail_hi - tail_lo, 1e-12)
            if total_span / tail_span >= 6.0 and tail_hi < all_lo + 0.30 * total_span:
                tx_lo, tx_hi = float(ep[mid]), float(ep[-1])
                tx_pad = 0.03 * max(tx_hi - tx_lo, 1.0)
                return (tx_lo - tx_pad, tx_hi + tx_pad), _padded_bounds(tail_lo, tail_hi)
    return None


def _plot_pair(
    ax: plt.Axes,
    ep: np.ndarray,
    tr: np.ndarray,
    va: np.ndarray,
    marker: Optional[str],
    linewidth: float = 1.8,
) -> None:
    kw = {"linewidth": linewidth, "marker": marker, "markersize": 3.5}
    if np.isfinite(tr).any():
        ax.plot(ep, tr, label="train", color=_TRAIN_COLOR, **kw)
    if np.isfinite(va).any():
        ax.plot(ep, va, label="val", color=_VAL_COLOR, **kw)
    ax.grid(True, alpha=0.3)


def _draw_break_marks(ax_top: plt.Axes, ax_bot: plt.Axes) -> None:
    d = 0.015
    kw = {"color": "0.25", "clip_on": False, "linewidth": 1.0}
    ax_top.plot((-d, +d), (-d, +d), transform=ax_top.transAxes, **kw)
    ax_top.plot((1 - d, 1 + d), (-d, +d), transform=ax_top.transAxes, **kw)
    ax_bot.plot((-d, +d), (1 - d, 1 + d), transform=ax_bot.transAxes, **kw)
    ax_bot.plot((1 - d, 1 + d), (1 - d, 1 + d), transform=ax_bot.transAxes, **kw)


def _render_error_cell(
    fig: plt.Figure,
    slot,
    ep: np.ndarray,
    tr: np.ndarray,
    va: np.ndarray,
    title: str,
    zoom: bool = False,
) -> None:
    """Render one error metric into ``slot`` (plain line plot; optional middle-cut/zoom)."""
    finite_all = np.concatenate([tr[np.isfinite(tr)], va[np.isfinite(va)]])
    marker = "o" if ep.size <= 15 else None

    if finite_all.size == 0:
        ax = fig.add_subplot(slot)
        ax.set_title(title)
        ax.text(0.5, 0.5, "waiting for unlock", ha="center", va="center", color="0.5")
        ax.set_xlabel("step")
        ax.grid(True, alpha=0.3)
        return

    cut = _detect_middle_cut(finite_all)
    if cut is not None:
        lo_lim, hi_lim = cut
        sub = slot.subgridspec(2, 1, height_ratios=[1.0, 1.3], hspace=0.08)
        ax_top = fig.add_subplot(sub[0])
        ax_bot = fig.add_subplot(sub[1], sharex=ax_top)
        _plot_pair(ax_top, ep, tr, va, marker)
        _plot_pair(ax_bot, ep, tr, va, marker)
        ax_top.set_ylim(*hi_lim)
        ax_bot.set_ylim(*lo_lim)
        ax_top.spines["bottom"].set_visible(False)
        ax_bot.spines["top"].set_visible(False)
        ax_top.tick_params(labelbottom=False, bottom=False)
        _draw_break_marks(ax_top, ax_bot)
        ax_top.set_title(f"{title} (cut)")
        ax_bot.set_xlabel("step")
        if ax_top.get_legend_handles_labels()[0]:
            ax_top.legend(loc="upper right", fontsize=8)
        return

    ax = fig.add_subplot(slot)
    _plot_pair(ax, ep, tr, va, marker)
    ax.set_title(title)
    ax.set_xlabel("step")
    zoom_region = _detect_zoom_region(ep, tr, va) if zoom else None
    if zoom_region is not None:
        (zx0, zx1), (zy0, zy1) = zoom_region
        if ax.get_legend_handles_labels()[0]:
            ax.legend(loc="upper left", fontsize=8)
        axins = ax.inset_axes([0.42, 0.44, 0.54, 0.48])
        _plot_pair(axins, ep, tr, va, marker, linewidth=1.3)
        axins.set_xlim(zx0, zx1)
        axins.set_ylim(zy0, zy1)
        axins.tick_params(labelsize=7)
        ax.indicate_inset_zoom(axins, edgecolor="0.4", alpha=0.8)
    elif ax.get_legend_handles_labels()[0]:
        ax.legend(loc="upper right", fontsize=8)


def plot_train_val_errors(
    epochs: Sequence[int],
    series: Mapping[str, Tuple[Sequence[float], Sequence[float]]],
    out_path: Optional[str] = None,
    titles: Optional[Mapping[str, str]] = None,
    separate_dir: Optional[str] = None,
    zoom: bool = False,
) -> None:
    """Draw individual train/val error plots (and optional combined grid if ``out_path`` set)."""
    keys = list(series.keys())
    if not keys:
        return
    if out_path:
        parent = os.path.dirname(out_path)
        if parent:
            os.makedirs(parent, exist_ok=True)
    if separate_dir:
        os.makedirs(separate_dir, exist_ok=True)

    ep = np.asarray(list(epochs), dtype=float)
    title_map = titles or {}

    if separate_dir:
        for key in keys:
            tr_vals, va_vals = series[key]
            tr = np.asarray(list(tr_vals), dtype=float)
            va = np.asarray(list(va_vals), dtype=float)
            title = title_map.get(key, key)
            fig_one = plt.figure(figsize=(6.5, 4.6))
            gs_one = fig_one.add_gridspec(1, 1)
            _render_error_cell(
                fig_one, gs_one[0, 0], ep, tr, va, title=title, zoom=zoom
            )
            fig_one.savefig(
                os.path.join(separate_dir, f"{key}.png"),
                dpi=150,
                bbox_inches="tight",
            )
            plt.close(fig_one)

    if out_path:
        n = len(keys)
        ncols = max(1, math.ceil(math.sqrt(n)))
        nrows = max(1, math.ceil(n / ncols))
        fig = plt.figure(figsize=(6.0 * ncols, 4.4 * nrows))
        outer = fig.add_gridspec(nrows, ncols, hspace=0.38, wspace=0.26)
        for i, key in enumerate(keys):
            r, c = divmod(i, ncols)
            tr_vals, va_vals = series[key]
            tr = np.asarray(list(tr_vals), dtype=float)
            va = np.asarray(list(va_vals), dtype=float)
            title = title_map.get(key, key)
            _render_error_cell(
                fig, outer[r, c], ep, tr, va, title=title, zoom=zoom
            )
        fig.suptitle("Train vs Val Error Metrics", fontsize=13, y=1.01)
        fig.savefig(out_path, dpi=150, bbox_inches="tight")
        plt.close(fig)


def select_fixed_indices(n_dataset: int, n_samples: int, seed: int) -> List[int]:
    """Random but fixed sample indices for visualization."""
    n = min(int(n_samples), int(n_dataset))
    if n <= 0:
        return []
    rng = np.random.default_rng(seed)
    return sorted(rng.choice(n_dataset, size=n, replace=False).tolist())


@torch.inference_mode()
def visualize_gt_masked_pred(
    model: nn.Module,
    dataset: Dataset,
    indices: Sequence[int],
    schedule: nn.Module,
    device: torch.device,
    out_path: str,
    epoch: int,
    prediction: str = "x0",
    infer_t: int = -1,
    amp_dtype: Optional[torch.dtype] = None,
    show_titles: bool = False,
) -> None:
    """Save fixed samples: gt | masked | predicted (one-step blind inpaint)."""
    if not indices:
        return
    parent = os.path.dirname(out_path)
    if parent:
        os.makedirs(parent, exist_ok=True)

    n = len(indices)
    fig, axes = plt.subplots(n, 3, figsize=(9, 3 * n), squeeze=False)
    model.eval()
    ac = (
        torch.amp.autocast(device_type=device.type, dtype=amp_dtype)
        if amp_dtype is not None
        else torch.amp.autocast(device_type=device.type, enabled=False)
    )
    for row, idx in enumerate(indices):
        sample = dataset[int(idx)]
        gt = sample["gt"].unsqueeze(0).to(device)
        mask = sample["mask"].unsqueeze(0).to(device)
        masked = sample["masked"].unsqueeze(0).to(device)
        structure = torch.cat(
            [
                sample["edge"].unsqueeze(0).to(device),
                sample["line"].unsqueeze(0).to(device),
                sample["dot"].unsqueeze(0).to(device),
            ],
            dim=1,
        )
        y = torch.zeros(1, dtype=torch.long, device=device)
        with ac:
            pred = schedule.inpaint_onestep(
                model,
                mask,
                masked,
                y=y,
                t_value=infer_t,
                prediction=prediction,
                structure=structure,
            ).float()

        panels = [
            (gt[0, 0].detach().cpu().numpy(), "gt"),
            (masked[0, 0].detach().cpu().numpy(), "masked"),
            (pred[0, 0].detach().cpu().numpy(), "predicted"),
        ]
        for col, (arr, title) in enumerate(panels):
            ax = axes[row, col]
            ax.imshow(arr, cmap="Reds", vmin=0.0, vmax=1.0, origin="upper")
            ax.set_xticks([])
            ax.set_yticks([])
            if show_titles and row == 0:
                ax.set_title(title)
            if show_titles and col == 0:
                ax.set_ylabel(f"idx={idx}", fontsize=9)

    if show_titles:
        fig.suptitle(f"Best step {epoch}  (one-step x0, blind)", fontsize=12)
        fig.tight_layout()
    else:
        fig.subplots_adjust(left=0, right=1, top=1, bottom=0, wspace=0.03, hspace=0.03)
    fig.savefig(out_path, dpi=150, bbox_inches="tight", pad_inches=0.02 if not show_titles else 0.1)
    plt.close(fig)


def save_sample_comparison_grid(
    gt: torch.Tensor,
    masked: torch.Tensor,
    pred_ddim: torch.Tensor,
    pred_onestep: Optional[torch.Tensor],
    indices: Sequence[int],
    out_path: str,
    step: int,
    ddim_steps: int,
    max_rows: int = 2,
    show_titles: bool = False,
) -> None:
    """Save validation comparison grid: gt | masked | DDIM-K | (1-step)."""
    n_avail = min(int(gt.shape[0]), int(max_rows))
    if n_avail <= 0:
        return
    parent = os.path.dirname(out_path)
    if parent:
        os.makedirs(parent, exist_ok=True)

    ncols = 4 if pred_onestep is not None else 3
    fig, axes = plt.subplots(n_avail, ncols, figsize=(3 * ncols, 3 * n_avail), squeeze=False)
    for row in range(n_avail):
        panels = [
            (gt[row, 0].detach().float().cpu().numpy(), "gt"),
            (masked[row, 0].detach().float().cpu().numpy(), "masked"),
            (pred_ddim[row, 0].detach().float().cpu().numpy(), f"ddim-{ddim_steps}"),
        ]
        if pred_onestep is not None:
            panels.append(
                (pred_onestep[row, 0].detach().float().cpu().numpy(), "1-step")
            )
        idx_label = int(indices[row]) if row < len(indices) else row
        for col, (arr, title) in enumerate(panels):
            ax = axes[row, col]
            ax.imshow(arr, cmap="Reds", vmin=0.0, vmax=1.0, origin="upper")
            ax.set_xticks([])
            ax.set_yticks([])
            if show_titles and row == 0:
                ax.set_title(title)
            if show_titles and col == 0:
                ax.set_ylabel(f"idx={idx_label}", fontsize=9)

    if show_titles:
        fig.suptitle(f"Val Samples at step {step:,}", fontsize=12)
        fig.tight_layout()
    else:
        fig.subplots_adjust(left=0, right=1, top=1, bottom=0, wspace=0.03, hspace=0.03)
    fig.savefig(out_path, dpi=150, bbox_inches="tight", pad_inches=0.02 if not show_titles else 0.1)
    plt.close(fig)
