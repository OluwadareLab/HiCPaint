from __future__ import annotations

import math
from typing import List

import torch
import torch.nn.functional as F


@torch.no_grad()
def compute_hicrep_scc_batch(
    mat1: torch.Tensor,
    mat2: torch.Tensor,
    resol: int = 25000,
    h: int = 1,
) -> List[float]:
    """Batched GPU HiCRep SCC for ``(B, H, W)`` tensors, exact to ``compute_hicrep_scc``."""
    b, rows, cols = mat1.shape
    size = min(rows, cols)
    if size <= 1 or b == 0:
        return [float("nan")] * b

    m1 = mat1[:, :size, :size].to(dtype=torch.float64)
    m2 = mat2[:, :size, :size].to(dtype=torch.float64)
    if h > 0:
        pad = (h, h, h, h)
        m1 = F.avg_pool2d(
            F.pad(m1.unsqueeze(1), pad, mode="replicate"),
            kernel_size=2 * h + 1,
            stride=1,
        )[:, 0]
        m2 = F.avg_pool2d(
            F.pad(m2.unsqueeze(1), pad, mode="replicate"),
            kernel_size=2 * h + 1,
            stride=1,
        )[:, 0]

    ub = size - 1
    dev = m1.device
    # Lower-triangular diagonals: row = col + dist for 0 <= dist <= ub, 0 <= col < size - dist.
    c_grid = torch.arange(size, device=dev)[:, None]
    d_grid = torch.arange(ub + 1, device=dev)[None, :]
    r_grid = c_grid + d_grid
    in_bounds = r_grid < size
    r_safe = r_grid.clamp_max(size - 1)

    d1 = m1[:, r_safe, c_grid.expand_as(r_safe)]  # (B, size, ub+1)
    d2 = m2[:, r_safe, c_grid.expand_as(r_safe)]
    keep = in_bounds.unsqueeze(0) & ~((d1 == 0.0) & (d2 == 0.0))

    n = keep.sum(dim=1)  # (B, ub+1)
    keep_f = keep.to(torch.float64)
    n_safe = n.clamp_min(1).to(torch.float64)
    mean1 = (d1 * keep_f).sum(dim=1, keepdim=True) / n_safe.unsqueeze(1)
    mean2 = (d2 * keep_f).sum(dim=1, keepdim=True) / n_safe.unsqueeze(1)
    c1 = (d1 - mean1) * keep_f
    c2 = (d2 - mean2) * keep_f

    inf_pos = torch.full_like(d1, float("inf"))
    inf_neg = torch.full_like(d1, float("-inf"))
    d1_const = torch.where(keep, d1, inf_pos).amin(dim=1) == torch.where(
        keep, d1, inf_neg
    ).amax(dim=1)
    d2_const = torch.where(keep, d2, inf_pos).amin(dim=1) == torch.where(
        keep, d2, inf_neg
    ).amax(dim=1)

    ss1 = (c1 * c1).sum(dim=1)
    ss2 = (c2 * c2).sum(dim=1)
    denom = torch.sqrt(ss1 * ss2)
    valid = (n >= 2) & (~d1_const) & (~d2_const) & (denom > 0.0)

    corr = torch.where(valid, (c1 * c2).sum(dim=1) / denom.clamp_min(1e-30), 0.0)
    valid = valid & torch.isfinite(corr)
    wei = (n.to(torch.float64) + 1.0) / 12.0 + 1e-10
    w_eff = torch.where(valid, wei, 0.0)
    w_sum = w_eff.sum(dim=1)
    scc = torch.where(
        w_sum > 0.0,
        (corr * w_eff).sum(dim=1) / w_sum.clamp_min(1e-30),
        float("nan"),
    )
    out = scc.tolist()
    return [float(v) if math.isfinite(v) else float("nan") for v in out]
