from __future__ import annotations

import math
from typing import Dict, List, Mapping, Optional, Tuple

import torch
import torch.nn as nn
from torchmetrics.image import PeakSignalNoiseRatio, StructuralSimilarityIndexMeasure
from torchmetrics.image.fid import FrechetInceptionDistance

from src.loss.losses import extract_hole_bboxes

from .hicrep import compute_hicrep_scc_batch, get_hicrep_scc


# Typical metric scales so equal weights ≈ equal vote after normalization.
_HICREP_SCALE = 1.0
_PSNR_SCALE = 40.0
_SSIM_SCALE = 1.0
_FID_SCALE = 350.0

# Priority order: HiCRep > SSIM > FID > PSNR.
_PRIORITY_ORDER: Tuple[str, ...] = ("hicrep", "ssim", "fid", "psnr")
DEFAULT_SELECTION_WEIGHTS: Dict[str, float] = {
    "hicrep": 4.0,
    "ssim": 3.0,
    "fid": 2.0,
    "psnr": 1.0,
}


def masked_selection_score(
    metrics: Dict[str, float],
    w_psnr: float = 1.0,
    w_ssim: float = 3.0,
    w_fid: float = 2.0,
    w_hicrep: float = 4.0,
) -> float:
    """Higher is better on masked hole (scale-normalized):

    ``w_hicrep*(HiCRep/1) + w_ssim*(SSIM/1) - w_fid*(FID/350) + w_psnr*(PSNR/40)``

    FID and HiCRep may be NaN early or on tiny holes; any non-finite optional
    term is skipped rather than invalidating the score.
    """
    psnr = float(metrics.get("psnr_masked", float("nan")))
    ssim = float(metrics.get("ssim_masked", float("nan")))
    fid = float(metrics.get("fid_masked", float("nan")))
    hicrep = float(metrics.get("hicrep_masked", float("nan")))
    if not math.isfinite(psnr) or not math.isfinite(ssim):
        return float("-inf")
    score = w_psnr * (psnr / _PSNR_SCALE) + w_ssim * (ssim / _SSIM_SCALE)
    if math.isfinite(hicrep):
        score += w_hicrep * (hicrep / _HICREP_SCALE)
    if math.isfinite(fid):
        score -= w_fid * (fid / _FID_SCALE)
    return score


def _row_step(h: Dict[str, float]) -> int:
    """Prefer ``step``; accept legacy ``epoch`` key from older runs."""
    if "step" in h:
        return int(h["step"])
    return int(h.get("epoch", 0))


def _eligible(
    history: List[Dict[str, float]], min_step: int = 0
) -> Tuple[List[Dict[str, float]], Tuple[str, ...]]:
    """Entries competing for best, plus the metric keys in play.

    Once any step has a finite FID or HiCRep, steps without them drop out so
    all candidates are compared on the exact same metrics.
    """
    rows = [
        h
        for h in history
        if _row_step(h) >= min_step
        and math.isfinite(float(h["psnr"]))
        and math.isfinite(float(h["ssim"]))
    ]
    active = {"psnr", "ssim"}
    with_fid = [h for h in rows if math.isfinite(float(h.get("fid", float("nan"))))]
    if with_fid:
        rows = with_fid
        active.add("fid")
    with_hicrep = [
        h for h in rows if math.isfinite(float(h.get("hicrep", float("nan"))))
    ]
    if with_hicrep:
        rows = with_hicrep
        active.add("hicrep")
    keys = tuple(k for k in _PRIORITY_ORDER if k in active)
    return rows, keys


def _oriented(h: Dict[str, float], keys: Tuple[str, ...]) -> Tuple[float, ...]:
    """Metric vector where higher is better (FID negated)."""
    return tuple(-float(h[k]) if k == "fid" else float(h[k]) for k in keys)


def pareto_front(
    history: List[Dict[str, float]], min_step: int = 0
) -> List[Dict[str, float]]:
    """Non-dominated entries over masked HiCRep (max), SSIM (max), FID (min), PSNR (max)."""
    rows, keys = _eligible(history, min_step)
    vecs = [_oriented(h, keys) for h in rows]
    front = []
    for i, vi in enumerate(vecs):
        dominated = any(
            all(a >= b for a, b in zip(vj, vi)) and any(a > b for a, b in zip(vj, vi))
            for j, vj in enumerate(vecs)
            if j != i
        )
        if not dominated:
            front.append(rows[i])
    return front


def balanced_score(
    norm_metrics: Mapping[str, float],
    weights: Optional[Mapping[str, float]] = None,
    balance_alpha: float = 0.5,
) -> float:
    """Combine worst-case balance and priority-weighted normalized mean in [0, 1].

    ``balance_alpha * min(norm) + (1 - balance_alpha) * weighted_mean(norm)``
    prevents any single metric from collapsing while breaking Pareto trade-offs
    according to ``weights`` (default priority: HiCRep > SSIM > FID > PSNR).
    """
    if not norm_metrics:
        return float("-inf")
    w_map = DEFAULT_SELECTION_WEIGHTS if weights is None else weights
    vals = [float(v) for v in norm_metrics.values()]
    worst = min(vals)
    w_vals = [max(0.0, float(w_map.get(k, 1.0))) for k in norm_metrics]
    w_sum = sum(w_vals)
    if w_sum > 0.0:
        w_mean = sum(w * float(norm_metrics[k]) for w, k in zip(w_vals, norm_metrics)) / w_sum
    else:
        w_mean = sum(vals) / len(vals)
    alpha = float(balance_alpha)
    return alpha * worst + (1.0 - alpha) * w_mean


def balanced_pick(
    history: List[Dict[str, float]],
    min_step: int = 0,
    weights: Optional[Mapping[str, float]] = None,
) -> Tuple[Optional[int], Dict[str, float], List[int]]:
    """Pick the optimal balanced Pareto checkpoint with priority weighting.

    Each active metric is min-max normalized to [0, 1] over all eligible steps
    (FID flipped) so vastly different ranges are directly comparable. From the
    non-dominated Pareto front, chooses the checkpoint maximizing
    :func:`balanced_score` (half worst-case floor, half priority-weighted mean),
    breaking exact ties in priority order ``(hicrep, ssim, fid, psnr)``.
    """
    rows, keys = _eligible(history, min_step)
    front = pareto_front(history, min_step)
    if not front:
        return None, {}, []
    vecs = [_oriented(h, keys) for h in rows]
    lo = [min(v[i] for v in vecs) for i in range(len(keys))]
    hi = [max(v[i] for v in vecs) for i in range(len(keys))]

    def norm_dict(h: Dict[str, float]) -> Dict[str, float]:
        v = _oriented(h, keys)
        return {
            k: (v[i] - lo[i]) / (hi[i] - lo[i]) if hi[i] > lo[i] else 1.0
            for i, k in enumerate(keys)
        }

    def pick_key(h: Dict[str, float]) -> Tuple[float, ...]:
        nd = norm_dict(h)
        return (balanced_score(nd, weights=weights), *(nd[k] for k in keys))

    best = max(front, key=pick_key)
    best_norm = norm_dict(best)
    return _row_step(best), best_norm, sorted(_row_step(h) for h in front)


def _nanmean(values: List[float]) -> float:
    finite = [v for v in values if math.isfinite(v)]
    return float(sum(finite) / len(finite)) if finite else float("nan")


def _to_rgb01(x: torch.Tensor) -> torch.Tensor:
    """(N,1,H,W) or (N,3,H,W) in [0,1] -> (N,3,H,W) float."""
    if x.shape[1] == 1:
        return x.repeat(1, 3, 1, 1)
    return x


def _crop_hole(
    pred: torch.Tensor,
    gt: torch.Tensor,
    mask: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Crop each sample to the axis-aligned bbox of the hole (``mask > 0.5``)."""
    has_hole, y0s, y1s, x0s, x1s = extract_hole_bboxes(mask)
    valid_idx = [i for i, ok in enumerate(has_hole) if ok]
    if not valid_idx:
        # Fallback: empty hole — return 1x1 zeros so SSIM still gets a tensor.
        z = pred.new_zeros((pred.shape[0], pred.shape[1], 1, 1))
        return z, z.clone()

    shapes = {(y1s[i] - y0s[i], x1s[i] - x0s[i]) for i in valid_idx}
    if len(shapes) == 1:
        ch, cw = next(iter(shapes))
        dev = pred.device
        idx_t = torch.tensor(valid_idx, device=dev, dtype=torch.long)
        y0_t = torch.tensor([y0s[i] for i in valid_idx], device=dev, dtype=torch.long)
        x0_t = torch.tensor([x0s[i] for i in valid_idx], device=dev, dtype=torch.long)
        yy = y0_t[:, None, None] + torch.arange(ch, device=dev)[None, :, None]
        xx = x0_t[:, None, None] + torch.arange(cw, device=dev)[None, None, :]
        p_c = pred[idx_t[:, None, None], :, yy, xx]  # (M, ch, cw, C)
        g_c = gt[idx_t[:, None, None], :, yy, xx]
        return p_c.permute(0, 3, 1, 2).contiguous(), g_c.permute(0, 3, 1, 2).contiguous()

    pred_crops: List[torch.Tensor] = [
        pred[i : i + 1, :, y0s[i] : y1s[i], x0s[i] : x1s[i]] for i in valid_idx
    ]
    gt_crops: List[torch.Tensor] = [
        gt[i : i + 1, :, y0s[i] : y1s[i], x0s[i] : x1s[i]] for i in valid_idx
    ]
    return torch.cat(pred_crops, dim=0), torch.cat(gt_crops, dim=0)


class ValImageMetrics(nn.Module):
    """Accumulates masked-hole PSNR/SSIM/FID/HiCRep over a val/test/infer pass."""

    def __init__(
        self, data_range: float = 1.0, hicrep_resol: int = 10000, hicrep_h: int = 1
    ):
        super().__init__()
        # Rank-0-only val must not all-reduce on compute (DDP is initialized).
        _sync = {"sync_on_compute": False}
        self.psnr_masked = PeakSignalNoiseRatio(data_range=data_range, **_sync)
        self.ssim_masked = StructuralSimilarityIndexMeasure(
            data_range=data_range, **_sync
        )
        self.fid_masked = FrechetInceptionDistance(
            feature=2048, normalize=True, **_sync
        )
        self.hicrep_resol = int(hicrep_resol)
        self.hicrep_h = int(hicrep_h)
        self._hicrep_masked: List[float] = []

    def _hicrep_batch(self, pred: torch.Tensor, gt: torch.Tensor) -> List[float]:
        return compute_hicrep_scc_batch(
            pred[:, 0], gt[:, 0], resol=self.hicrep_resol, h=self.hicrep_h
        )

    def reset(self) -> None:
        self._hicrep_masked.clear()
        self.psnr_masked.reset()
        self.ssim_masked.reset()
        self.fid_masked.reset()

    @torch.no_grad()
    def update(self, pred: torch.Tensor, gt: torch.Tensor, mask: torch.Tensor) -> None:
        pred = pred.clamp(0.0, 1.0)
        gt = gt.clamp(0.0, 1.0)
        pred_hole, gt_hole = _crop_hole(pred, gt, mask)
        self.psnr_masked.update(pred_hole, gt_hole)
        self.ssim_masked.update(pred_hole, gt_hole)
        real_h = _to_rgb01(gt_hole)
        fake_h = _to_rgb01(pred_hole)
        self.fid_masked.update(real_h, real=True)
        self.fid_masked.update(fake_h, real=False)
        if pred_hole.shape[-2] > 1 and pred_hole.shape[-1] > 1:
            self._hicrep_masked.extend(self._hicrep_batch(pred_hole, gt_hole))

    @torch.no_grad()
    def compute(self) -> Dict[str, float]:
        out = {
            "psnr_masked": float(self.psnr_masked.compute().item()),
            "ssim_masked": float(self.ssim_masked.compute().item()),
            "hicrep_masked": _nanmean(self._hicrep_masked),
        }
        try:
            out["fid_masked"] = float(self.fid_masked.compute().item())
        except Exception:
            out["fid_masked"] = float("nan")
        return out
