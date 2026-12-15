from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Dict, List, Mapping, Optional, Sequence, Tuple

import torch
import torch.nn as nn
from torchmetrics.functional.image.psnr import _psnr_compute
from torchmetrics.functional.image.ssim import _ssim_update
from torchmetrics.image import PeakSignalNoiseRatio, StructuralSimilarityIndexMeasure
from torchmetrics.image.fid import FrechetInceptionDistance, _compute_fid

from src.loss.losses import extract_hole_bboxes

from .hicrep import compute_hicrep_scc_batch


# Max/worst bounds so normalized values lie cleanly in [0, 1].
_HICREP_SCALE = 1.0
_SSIM_SCALE = 1.0
_PSNR_SCALE = 40.0
_FID_SCALE = 400.0

_PRIORITY_ORDER: Tuple[str, ...] = ("hicrep", "ssim", "psnr", "fid")
DEFAULT_SELECTION_WEIGHTS: Dict[str, float] = {
    "hicrep": 0.25,
    "ssim": 0.25,
    "psnr": 0.25,
    "fid": 0.25,
}


@dataclass(frozen=True)
class CompositeScoreBreakdown:
    """Raw, [0, 1]-normalized, and priority-weighted composite score details."""

    score: float
    raw: Dict[str, float]
    norm: Dict[str, float]
    contrib: Dict[str, float]
    weights: Dict[str, float]


def _clamp01(value: float) -> float:
    return max(0.0, min(1.0, float(value)))


def masked_composite_breakdown(
    metrics: Mapping[str, float],
    w_hicrep: float = 0.25,
    w_ssim: float = 0.25,
    w_psnr: float = 0.25,
    w_fid: float = 0.25,
    hicrep_scale: float = _HICREP_SCALE,
    ssim_scale: float = _SSIM_SCALE,
    psnr_scale: float = _PSNR_SCALE,
    fid_scale: float = _FID_SCALE,
    allow_nonfinite_fid: bool = False,
) -> CompositeScoreBreakdown:
    """Compute an equal-contribution [0, 1] composite score on masked hole metrics.

    Normalized components:
      - ``norm_hicrep = clip(HiCRep / hicrep_scale, 0, 1)``  (default max=1.0)
      - ``norm_ssim   = clip(SSIM   / ssim_scale,   0, 1)``  (default max=1.0)
      - ``norm_psnr   = clip(PSNR   / psnr_scale,   0, 1)``  (default max=40.0)
      - ``norm_fid    = clip(1 - max(0, FID) / fid_scale, 0, 1)`` (default worst=400.0)

    Weights are normalized to sum to 1.0 (default 0.25 each). Any non-finite metric
    yields ``score = nan`` (divergence guard) unless ``allow_nonfinite_fid=True``
    and only ``fid_masked`` is non-finite.
    """
    raw = {
        "hicrep": float(metrics.get("hicrep_masked", float("nan"))),
        "ssim": float(metrics.get("ssim_masked", float("nan"))),
        "psnr": float(metrics.get("psnr_masked", float("nan"))),
        "fid": float(metrics.get("fid_masked", float("nan"))),
    }
    raw_weights = {
        "hicrep": max(0.0, float(w_hicrep)),
        "ssim": max(0.0, float(w_ssim)),
        "psnr": max(0.0, float(w_psnr)),
        "fid": max(0.0, float(w_fid)),
    }
    for name, scale in (
        ("hicrep_scale", hicrep_scale),
        ("ssim_scale", ssim_scale),
        ("psnr_scale", psnr_scale),
        ("fid_scale", fid_scale),
    ):
        if float(scale) <= 0.0:
            raise ValueError(f"{name} must be > 0, got {scale}")

    fid_ok = math.isfinite(raw["fid"])
    core_ok = (
        math.isfinite(raw["hicrep"])
        and math.isfinite(raw["ssim"])
        and math.isfinite(raw["psnr"])
    )
    if not core_ok or (not fid_ok and not allow_nonfinite_fid):
        nan_map = {k: float("nan") for k in _PRIORITY_ORDER}
        w_sum = sum(raw_weights.values())
        norm_w = (
            {k: raw_weights[k] / w_sum for k in _PRIORITY_ORDER}
            if w_sum > 0.0
            else {k: 0.25 for k in _PRIORITY_ORDER}
        )
        return CompositeScoreBreakdown(
            score=float("nan"),
            raw=raw,
            norm=nan_map,
            contrib=dict(nan_map),
            weights=norm_w,
        )

    active_weights = dict(raw_weights)
    if not fid_ok:
        active_weights["fid"] = 0.0
    w_sum = sum(active_weights.values())
    if w_sum <= 0.0:
        raise ValueError("At least one composite metric weight must be > 0")
    weights = {k: active_weights[k] / w_sum for k in _PRIORITY_ORDER}

    norm = {
        "hicrep": _clamp01(raw["hicrep"] / float(hicrep_scale)),
        "ssim": _clamp01(raw["ssim"] / float(ssim_scale)),
        "psnr": _clamp01(raw["psnr"] / float(psnr_scale)),
        "fid": (
            _clamp01(1.0 - max(0.0, raw["fid"]) / float(fid_scale))
            if fid_ok
            else float("nan")
        ),
    }
    contrib = {
        k: (weights[k] * norm[k] if math.isfinite(norm[k]) else 0.0)
        for k in _PRIORITY_ORDER
    }
    score = float(sum(contrib.values()))
    return CompositeScoreBreakdown(
        score=score,
        raw=raw,
        norm=norm,
        contrib=contrib,
        weights=weights,
    )


def masked_selection_score(
    metrics: Mapping[str, float],
    w_psnr: float = 0.25,
    w_ssim: float = 0.25,
    w_fid: float = 0.25,
    w_hicrep: float = 0.25,
    psnr_scale: float = _PSNR_SCALE,
    ssim_scale: float = _SSIM_SCALE,
    fid_scale: float = _FID_SCALE,
    hicrep_scale: float = _HICREP_SCALE,
    allow_nonfinite_fid: bool = False,
) -> float:
    """Scale-balanced [0, 1] composite score on masked hole (higher is better)."""
    return masked_composite_breakdown(
        metrics,
        w_hicrep=w_hicrep,
        w_ssim=w_ssim,
        w_psnr=w_psnr,
        w_fid=w_fid,
        hicrep_scale=hicrep_scale,
        ssim_scale=ssim_scale,
        psnr_scale=psnr_scale,
        fid_scale=fid_scale,
        allow_nonfinite_fid=allow_nonfinite_fid,
    ).score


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


def _crop_hole_with_mask(
    pred: torch.Tensor,
    gt: torch.Tensor,
    mask: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Crop each sample to the hole bbox and zero out non-mask diffs inside it."""
    has_hole, y0s, y1s, x0s, x1s = extract_hole_bboxes(mask)
    valid_idx = [i for i, ok in enumerate(has_hole) if ok]
    if not valid_idx:
        # Fallback: empty hole — return 1x1 zeros so downstream metrics get a valid tensor.
        z = pred.new_zeros((pred.shape[0], pred.shape[1], 1, 1))
        m_z = torch.zeros((pred.shape[0], 1, 1, 1), device=pred.device, dtype=torch.bool)
        return z, z.clone(), m_z

    mask_bin = mask[:, :1] > 0.5
    shapes = {(y1s[i] - y0s[i], x1s[i] - x0s[i]) for i in valid_idx}
    if len(shapes) == 1:
        ch, cw = next(iter(shapes))
        dev = pred.device
        idx_t = torch.tensor(valid_idx, device=dev, dtype=torch.long)
        y0_t = torch.tensor([y0s[i] for i in valid_idx], device=dev, dtype=torch.long)
        x0_t = torch.tensor([x0s[i] for i in valid_idx], device=dev, dtype=torch.long)
        yy = y0_t[:, None, None] + torch.arange(ch, device=dev)[None, :, None]
        xx = x0_t[:, None, None] + torch.arange(cw, device=dev)[None, None, :]
        p_c = pred[idx_t[:, None, None], :, yy, xx].permute(0, 3, 1, 2).contiguous()
        g_c = gt[idx_t[:, None, None], :, yy, xx].permute(0, 3, 1, 2).contiguous()
        m_c = mask_bin[idx_t[:, None, None], :, yy, xx].permute(0, 3, 1, 2).contiguous()
        return torch.where(m_c, p_c, g_c), g_c, m_c

    pred_crops: List[torch.Tensor] = []
    gt_crops: List[torch.Tensor] = []
    mask_crops: List[torch.Tensor] = []
    for i in valid_idx:
        sl_y = slice(y0s[i], y1s[i])
        sl_x = slice(x0s[i], x1s[i])
        m_i = mask_bin[i : i + 1, :, sl_y, sl_x]
        g_i = gt[i : i + 1, :, sl_y, sl_x]
        p_i = torch.where(m_i, pred[i : i + 1, :, sl_y, sl_x], g_i)
        pred_crops.append(p_i)
        gt_crops.append(g_i)
        mask_crops.append(m_i)
    return (
        torch.cat(pred_crops, dim=0),
        torch.cat(gt_crops, dim=0),
        torch.cat(mask_crops, dim=0),
    )


def _crop_hole(
    pred: torch.Tensor,
    gt: torch.Tensor,
    mask: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Crop each sample to the axis-aligned bbox of the hole (``mask > 0.5``)."""
    pred_hole, gt_hole, _ = _crop_hole_with_mask(pred, gt, mask)
    return pred_hole, gt_hole


class ValImageMetrics(nn.Module):
    """Accumulates masked-hole PSNR/SSIM/FID/HiCRep over a val/test/infer pass."""

    def __init__(
        self, data_range: float = 1.0, hicrep_resol: int = 10000, hicrep_h: int = 1
    ):
        super().__init__()
        self.data_range = float(data_range)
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
        self.register_buffer("_psnr_sse", torch.tensor(0.0, dtype=torch.float64), persistent=False)
        self.register_buffer("_psnr_n", torch.tensor(0, dtype=torch.int64), persistent=False)

    def _hicrep_batch(self, pred: torch.Tensor, gt: torch.Tensor) -> List[float]:
        return compute_hicrep_scc_batch(
            pred[:, 0], gt[:, 0], resol=self.hicrep_resol, h=self.hicrep_h
        )

    def reset(self) -> None:
        self._hicrep_masked.clear()
        self.psnr_masked.reset()
        self.ssim_masked.reset()
        self.fid_masked.reset()
        self._psnr_sse.zero_()
        self._psnr_n.zero_()

    @torch.no_grad()
    def update(self, pred: torch.Tensor, gt: torch.Tensor, mask: torch.Tensor) -> None:
        pred = pred.clamp(0.0, 1.0)
        gt = gt.clamp(0.0, 1.0)
        pred_hole, gt_hole, mask_hole = _crop_hole_with_mask(pred, gt, mask)
        m_f = mask_hole.to(dtype=torch.float64)
        self._psnr_sse += ((pred_hole.double() - gt_hole.double()) ** 2 * m_f).sum()
        self._psnr_n += mask_hole.sum().to(torch.int64) * int(pred_hole.shape[1])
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
        if int(self._psnr_n.item()) > 0:
            psnr_val = float(
                _psnr_compute(
                    self._psnr_sse,
                    self._psnr_n,
                    torch.tensor(self.data_range, dtype=torch.float64, device=self._psnr_sse.device),
                ).item()
            )
        else:
            psnr_val = float("nan")
        out = {
            "psnr_masked": psnr_val,
            "ssim_masked": float(self.ssim_masked.compute().item()),
            "hicrep_masked": _nanmean(self._hicrep_masked),
        }
        try:
            out["fid_masked"] = float(self.fid_masked.compute().item())
        except Exception:
            out["fid_masked"] = float("nan")
        return out


@dataclass
class BatchMetricFeatures:
    """Per-sample CPU metric features extracted from one batch."""

    sse: torch.Tensor
    n_obs: torch.Tensor
    ssim: torch.Tensor
    real_feats: torch.Tensor
    fake_feats: torch.Tensor
    hicrep: List[float]


class SharedMetricExtractor(nn.Module):
    """Runs InceptionV3 and per-sample PSNR/SSIM/HiCRep once per batch on device."""

    def __init__(
        self, data_range: float = 1.0, hicrep_resol: int = 10000, hicrep_h: int = 1
    ):
        super().__init__()
        self.data_range = float(data_range)
        self.hicrep_resol = int(hicrep_resol)
        self.hicrep_h = int(hicrep_h)
        # Keep only one InceptionV3 on GPU; stats live in CPU MetricAccumulators.
        self._fid = FrechetInceptionDistance(
            feature=2048, normalize=True, sync_on_compute=False
        )
        self.register_buffer("_data_range_t", torch.tensor(float(data_range)))

    @torch.no_grad()
    def extract(
        self, pred: torch.Tensor, gt: torch.Tensor, mask: torch.Tensor
    ) -> BatchMetricFeatures:
        pred = pred.clamp(0.0, 1.0)
        gt = gt.clamp(0.0, 1.0)
        pred_hole, gt_hole, mask_hole = _crop_hole_with_mask(pred, gt, mask)
        b = int(pred_hole.shape[0])

        m_f = mask_hole.to(dtype=torch.float64)
        sse = ((pred_hole.double() - gt_hole.double()) ** 2 * m_f).sum(dim=(1, 2, 3))
        n_obs = mask_hole.sum(dim=(1, 2, 3)).to(torch.int64) * int(pred_hole.shape[1])
        ssim_vals = _ssim_update(pred_hole, gt_hole, data_range=self.data_range)
        if ssim_vals.ndim == 0:
            ssim_vals = ssim_vals.unsqueeze(0)

        real_u8 = (_to_rgb01(gt_hole) * 255).byte()
        fake_u8 = (_to_rgb01(pred_hole) * 255).byte()
        real_feats = self._fid.inception(real_u8).double()
        fake_feats = self._fid.inception(fake_u8).double()
        if real_feats.dim() == 1:
            real_feats = real_feats.unsqueeze(0)
            fake_feats = fake_feats.unsqueeze(0)

        if pred_hole.shape[-2] > 1 and pred_hole.shape[-1] > 1:
            hicrep = compute_hicrep_scc_batch(
                pred_hole[:, 0], gt_hole[:, 0], resol=self.hicrep_resol, h=self.hicrep_h
            )
        else:
            hicrep = [float("nan")] * b

        return BatchMetricFeatures(
            sse=sse.detach().to(device="cpu", dtype=torch.float64),
            n_obs=n_obs.detach().to(device="cpu", dtype=torch.int64),
            ssim=ssim_vals.detach().to(device="cpu", dtype=torch.float64),
            real_feats=real_feats.detach().cpu(),
            fake_feats=fake_feats.detach().cpu(),
            hicrep=hicrep,
        )


class MetricAccumulator:
    """Lightweight CPU accumulator for pooled PSNR/SSIM/FID/HiCRep."""

    def __init__(self, data_range: float = 1.0, feat_dim: int = 2048):
        self.data_range = float(data_range)
        self.feat_dim = int(feat_dim)
        self._sse_sum = torch.tensor(0.0, dtype=torch.float64)
        self._n_obs_sum = torch.tensor(0, dtype=torch.int64)
        self._ssim_sum = 0.0
        self._count = 0
        self._hicrep: List[float] = []
        self._real_sum = torch.zeros(self.feat_dim, dtype=torch.float64)
        self._real_cov_sum = torch.zeros(
            (self.feat_dim, self.feat_dim), dtype=torch.float64
        )
        self._fake_sum = torch.zeros(self.feat_dim, dtype=torch.float64)
        self._fake_cov_sum = torch.zeros(
            (self.feat_dim, self.feat_dim), dtype=torch.float64
        )
        self._fid_count = 0

    @property
    def count(self) -> int:
        return self._count

    def reset(self) -> None:
        self._sse_sum.zero_()
        self._n_obs_sum.zero_()
        self._ssim_sum = 0.0
        self._count = 0
        self._hicrep.clear()
        self._real_sum.zero_()
        self._real_cov_sum.zero_()
        self._fake_sum.zero_()
        self._fake_cov_sum.zero_()
        self._fid_count = 0

    def update(
        self, feats: BatchMetricFeatures, indices: Optional[Sequence[int]] = None
    ) -> None:
        if indices is None:
            sse, n_obs, ssim = feats.sse, feats.n_obs, feats.ssim
            rf, ff = feats.real_feats, feats.fake_feats
            hic = feats.hicrep
        else:
            if len(indices) == 0:
                return
            idx = torch.as_tensor(indices, dtype=torch.long)
            sse, n_obs, ssim = feats.sse[idx], feats.n_obs[idx], feats.ssim[idx]
            rf, ff = feats.real_feats[idx], feats.fake_feats[idx]
            hic = [feats.hicrep[int(i)] for i in indices]

        n = int(sse.shape[0])
        if n == 0:
            return
        self._sse_sum += sse.sum()
        self._n_obs_sum += n_obs.sum()
        self._ssim_sum += float(ssim.sum().item())
        self._count += n
        self._hicrep.extend(hic)
        self._real_sum += rf.sum(dim=0)
        self._real_cov_sum += rf.t().mm(rf)
        self._fake_sum += ff.sum(dim=0)
        self._fake_cov_sum += ff.t().mm(ff)
        self._fid_count += n

    def merge(self, other: "MetricAccumulator") -> None:
        """Pool sufficient statistics from a child accumulator in O(1)."""
        if other._count == 0:
            return
        self._sse_sum += other._sse_sum
        self._n_obs_sum += other._n_obs_sum
        self._ssim_sum += other._ssim_sum
        self._count += other._count
        self._hicrep.extend(other._hicrep)
        self._real_sum += other._real_sum
        self._real_cov_sum += other._real_cov_sum
        self._fake_sum += other._fake_sum
        self._fake_cov_sum += other._fake_cov_sum
        self._fid_count += other._fid_count

    def compute(self) -> Dict[str, float]:
        if self._count == 0 or int(self._n_obs_sum.item()) == 0:
            return {
                "psnr_masked": float("nan"),
                "ssim_masked": float("nan"),
                "fid_masked": float("nan"),
                "hicrep_masked": float("nan"),
            }
        psnr = float(
            _psnr_compute(
                self._sse_sum,
                self._n_obs_sum,
                torch.tensor(self.data_range, dtype=torch.float64),
            ).item()
        )
        ssim = float(self._ssim_sum / self._count)
        hicrep = _nanmean(self._hicrep)
        fid = float("nan")
        if self._fid_count >= 2:
            try:
                n = float(self._fid_count)
                mean_r = (self._real_sum / n).unsqueeze(0)
                mean_f = (self._fake_sum / n).unsqueeze(0)
                cov_r = (self._real_cov_sum - n * mean_r.t().mm(mean_r)) / (n - 1.0)
                cov_f = (self._fake_cov_sum - n * mean_f.t().mm(mean_f)) / (n - 1.0)
                fid = float(
                    _compute_fid(
                        mean_r.squeeze(0), cov_r, mean_f.squeeze(0), cov_f
                    ).item()
                )
            except Exception:
                fid = float("nan")
        return {
            "psnr_masked": psnr,
            "ssim_masked": ssim,
            "fid_masked": fid,
            "hicrep_masked": hicrep,
        }
