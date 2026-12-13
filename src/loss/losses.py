from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


def mse_loss(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """Mean squared error between ``pred`` and ``target``."""
    return F.mse_loss(pred, target)


def masked_mse_loss(
    pred: torch.Tensor,
    target: torch.Tensor,
    mask: torch.Tensor,
) -> torch.Tensor:
    """MSE averaged only over hole pixels where ``mask == 1``."""
    diff = (pred - target) ** 2 * mask
    denom = mask.sum().clamp_min(1.0)
    return diff.sum() / denom


HoleBBoxes = tuple[list[bool], list[int], list[int], list[int], list[int]]


def extract_hole_bboxes(mask: torch.Tensor) -> HoleBBoxes:
    """Compute per-sample ``(has_hole, y0, y1, x0, x1)`` hole bounding boxes."""
    m = mask[:, 0] > 0.5
    _, h, w = m.shape
    row_any = m.any(dim=2)
    col_any = m.any(dim=1)
    has_hole = row_any.any(dim=1)
    row_i = row_any.to(torch.int64)
    col_i = col_any.to(torch.int64)
    y0 = row_i.argmax(dim=1)
    y1 = h - row_i.flip(1).argmax(dim=1)
    x0 = col_i.argmax(dim=1)
    x1 = w - col_i.flip(1).argmax(dim=1)
    packed = torch.stack([has_hole.to(torch.int64), y0, y1, x0, x1], dim=0).cpu().tolist()
    return (
        [bool(v) for v in packed[0]],
        packed[1],
        packed[2],
        packed[3],
        packed[4],
    )


def _gather_crops(
    pred: torch.Tensor,
    target: torch.Tensor,
    indices: list[int],
    y0s: list[int],
    x0s: list[int],
    crop_h: int,
    crop_w: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Gather ``(M, crop_h, crop_w)`` crops for samples sharing uniform crop size."""
    dev = pred.device
    idx_t = torch.tensor(indices, device=dev, dtype=torch.long)
    y0_t = torch.tensor(y0s, device=dev, dtype=torch.long)
    x0_t = torch.tensor(x0s, device=dev, dtype=torch.long)
    yy = y0_t[:, None, None] + torch.arange(crop_h, device=dev)[None, :, None]
    xx = x0_t[:, None, None] + torch.arange(crop_w, device=dev)[None, None, :]
    return pred[idx_t[:, None, None], 0, yy, xx], target[idx_t[:, None, None], 0, yy, xx], idx_t


def _sample_weights_for(
    sample_weight: torch.Tensor | None,
    idx_t: torch.Tensor,
    like: torch.Tensor,
) -> torch.Tensor:
    """Return non-negative weights for ``idx_t`` (clamped at 0; no CPU sync)."""
    if sample_weight is None:
        return like.new_ones((idx_t.shape[0],))
    w = sample_weight[idx_t].to(dtype=like.dtype)
    return torch.where(w > 0.0, w, w.new_zeros(()))


def masked_l1_loss(
    pred: torch.Tensor,
    target: torch.Tensor,
    mask: torch.Tensor,
    sample_weight: torch.Tensor | None = None,
) -> torch.Tensor:
    """L1 averaged only over hole pixels where ``mask == 1``.

    Optional ``sample_weight`` ``(B,)`` gates per sample (e.g. low-``t`` only).
    """
    err = (pred - target).abs() * mask
    if sample_weight is None:
        return err.sum() / mask.sum().clamp_min(1.0)
    w = sample_weight.to(dtype=err.dtype)
    w_b = w.reshape(-1, *([1] * (err.ndim - 1)))
    per_sample_hole = mask.reshape(mask.shape[0], -1).sum(dim=1).clamp_min(1.0)
    denom = (per_sample_hole * w).sum()
    return torch.where(
        w.sum() > 0.0,
        (err * w_b).sum() / denom.clamp_min(1.0),
        pred.new_zeros(()),
    )


def masked_charbonnier_loss(
    pred: torch.Tensor,
    target: torch.Tensor,
    mask: torch.Tensor,
    eps: float = 1e-3,
    sample_weight: torch.Tensor | None = None,
) -> torch.Tensor:
    """``sqrt((p - t)^2 + eps^2)`` over hole pixels: L1-like tails, L2-like near zero.

    Less blur-prone than MSE while staying smooth at the origin.
    """
    err = (torch.sqrt((pred - target) ** 2 + eps * eps) - eps) * mask
    if sample_weight is None:
        return err.sum() / mask.sum().clamp_min(1.0)
    w = sample_weight.to(dtype=err.dtype)
    w_b = w.reshape(-1, *([1] * (err.ndim - 1)))
    per_sample_hole = mask.reshape(mask.shape[0], -1).sum(dim=1).clamp_min(1.0)
    denom = (per_sample_hole * w).sum()
    return torch.where(
        w.sum() > 0.0,
        (err * w_b).sum() / denom.clamp_min(1.0),
        pred.new_zeros(()),
    )


def _hole_bbox(mask_2d: torch.Tensor) -> tuple[int, int, int, int] | None:
    """Tight bounding box ``(y0, y1, x0, x1)`` of ``mask_2d > 0.5``, or ``None``."""
    m = mask_2d > 0.5
    if not bool(m.any().item()):
        return None
    ys = m.any(dim=1).nonzero(as_tuple=False).squeeze(1)
    xs = m.any(dim=0).nonzero(as_tuple=False).squeeze(1)
    return (
        int(ys[0].item()),
        int(ys[-1].item()) + 1,
        int(xs[0].item()),
        int(xs[-1].item()) + 1,
    )


def _reduce_per_sample(
    losses: list[torch.Tensor],
    weights: list[torch.Tensor],
    like: torch.Tensor,
) -> torch.Tensor:
    if not losses:
        return like.new_zeros(())
    w = torch.stack(weights)
    return (torch.stack(losses) * w).sum() / w.sum().clamp_min(1.0)


def _crop_hole_rect(
    pred: torch.Tensor,
    target: torch.Tensor,
    mask: torch.Tensor,
    index: int,
    min_size: int,
) -> tuple[torch.Tensor, torch.Tensor] | None:
    """Hole bbox crop for sample ``index``; ``None`` if either side < ``min_size``."""
    box = _hole_bbox(mask[index, 0])
    if box is None:
        return None
    y0, y1, x0, x1 = box
    if min(y1 - y0, x1 - x0) < min_size:
        return None
    return pred[index, 0, y0:y1, x0:x1], target[index, 0, y0:y1, x0:x1]


def _crop_hole_on_diagonal(
    pred: torch.Tensor,
    target: torch.Tensor,
    mask: torch.Tensor,
    index: int,
    min_size: int,
) -> tuple[torch.Tensor, torch.Tensor] | None:
    """Square crop of the hole bbox that lies on the map's main diagonal.

    Diagonal-anchored scores (insulation) are undefined for off-diagonal holes,
    which return ``None``.
    """
    box = _hole_bbox(mask[index, 0])
    if box is None:
        return None
    y0, y1, x0, x1 = box
    a, b = max(y0, x0), min(y1, x1)
    if b - a < min_size:
        return None
    return pred[index, 0, a:b, a:b], target[index, 0, a:b, a:b]


def _strata_offsets(h: int, w: int) -> range:
    """Every diagonal offset of an ``(h, w)`` crop; each one is a single genomic distance.

    Both signs are kept: an off-diagonal or asymmetric hole has no mirror strata.
    """
    return range(-(h - 1), w)


def stratum_corr_loss(
    pred: torch.Tensor,
    target: torch.Tensor,
    mask: torch.Tensor,
    sample_weight: torch.Tensor | None = None,
    max_stratum: int | None = None,
    hole_bboxes: HoleBBoxes | None = None,
) -> torch.Tensor:
    """``1 - mean_k Pearson(diag_k)`` over the hole crop (differentiable HiCRep/SCC).

    Hi-C intensity decays with genomic distance, so plain pixel losses are dominated
    by the near-diagonal band; correlating each distance stratum separately keeps the
    far-from-diagonal structure in the objective.
    """
    has_hole, y0s, y1s, x0s, x1s = (
        extract_hole_bboxes(mask) if hole_bboxes is None else hole_bboxes
    )
    valid_idx: list[int] = []
    valid_y0: list[int] = []
    valid_x0: list[int] = []
    shapes: set[tuple[int, int]] = set()
    for i in range(pred.shape[0]):
        if not has_hole[i]:
            continue
        ch = y1s[i] - y0s[i]
        cw = x1s[i] - x0s[i]
        if min(ch, cw) < 4:
            continue
        valid_idx.append(i)
        valid_y0.append(y0s[i])
        valid_x0.append(x0s[i])
        shapes.add((ch, cw))

    if not valid_idx:
        return pred.new_zeros(())

    if len(shapes) == 1:
        ch, cw = next(iter(shapes))
        p_crop, t_crop, idx_t = _gather_crops(
            pred, target, valid_idx, valid_y0, valid_x0, ch, cw
        )
        w_v = _sample_weights_for(sample_weight, idx_t, pred)
        dev = pred.device
        total_d = ch + cw - 1
        r_idx = torch.arange(ch, device=dev)[:, None]
        c_idx = torch.arange(cw, device=dev)[None, :]
        d_idx = c_idx + (ch - 1 - r_idx)

        p_pad = p_crop.new_zeros((len(valid_idx), ch, total_d))
        t_pad = t_crop.new_zeros((len(valid_idx), ch, total_d))
        p_pad[:, r_idx, d_idx] = p_crop
        t_pad[:, r_idx, d_idx] = t_crop

        valid_map = pred.new_zeros((1, ch, total_d))
        valid_map[:, r_idx, d_idx] = 1.0
        n_k = valid_map.sum(dim=1)  # (1, total_d)
        k_vals = torch.arange(total_d, device=dev) - (ch - 1)
        keep_col = n_k[0] >= 3
        if max_stratum is not None:
            keep_col = keep_col & (k_vals.abs() < int(max_stratum))
            if not bool(keep_col.any().item()):
                return pred.new_zeros(())

        p_pad = p_pad[:, :, keep_col]
        t_pad = t_pad[:, :, keep_col]
        valid_f = valid_map[:, :, keep_col]
        n_k_f = n_k[:, keep_col].unsqueeze(1)  # (1, 1, D_v)

        p_mean = p_pad.sum(dim=1, keepdim=True) / n_k_f
        t_mean = t_pad.sum(dim=1, keepdim=True) / n_k_f
        pk = (p_pad - p_mean) * valid_f
        tk = (t_pad - t_mean) * valid_f
        p_norm = pk.norm(dim=1)
        t_norm = tk.norm(dim=1)
        good = t_norm >= 1e-6
        denom = (p_norm * t_norm).clamp_min(1e-8)
        corr = torch.where(good, (pk * tk).sum(dim=1) / denom, pred.new_zeros(()))
        good_count = good.sum(dim=1)
        has_corrs = good_count > 0
        sample_loss = torch.where(
            has_corrs,
            1.0 - corr.sum(dim=1) / good_count.clamp_min(1),
            pred.new_zeros(()),
        )
        eff_w = torch.where(has_corrs & (w_v > 0.0), w_v, pred.new_zeros(()))
        eff_sum = eff_w.sum()
        return torch.where(
            eff_sum > 0.0,
            (sample_loss * eff_w).sum() / eff_sum.clamp_min(1.0),
            pred.new_zeros(()),
        )

    losses: list[torch.Tensor] = []
    weights: list[torch.Tensor] = []
    for i in valid_idx:
        w_i = pred.new_ones(()) if sample_weight is None else sample_weight[i]
        if float(w_i.detach().item()) <= 0.0:
            continue
        p = pred[i, 0, y0s[i] : y1s[i], x0s[i] : x1s[i]]
        t = target[i, 0, y0s[i] : y1s[i], x0s[i] : x1s[i]]
        corrs: list[torch.Tensor] = []
        for k in _strata_offsets(*p.shape):
            if max_stratum is not None and abs(k) >= int(max_stratum):
                continue
            pk = torch.diagonal(p, offset=k)
            tk = torch.diagonal(t, offset=k)
            if pk.numel() < 3:
                continue
            pk = pk - pk.mean()
            tk = tk - tk.mean()
            t_norm = tk.norm()
            if float(t_norm.detach().item()) < 1e-6:
                continue
            corrs.append((pk * tk).sum() / (pk.norm() * t_norm).clamp_min(1e-8))
        if not corrs:
            continue
        losses.append(1.0 - torch.stack(corrs).mean())
        weights.append(w_i.to(dtype=pred.dtype))
    return _reduce_per_sample(losses, weights, pred)


def distance_weighted_loss(
    pred: torch.Tensor,
    target: torch.Tensor,
    mask: torch.Tensor,
    sample_weight: torch.Tensor | None = None,
    eps: float = 1e-3,
) -> torch.Tensor:
    """Per-stratum L1 on the hole crop, each diagonal scaled by ``1 / (std_k + eps)``.

    Rebalances the contact-decay profile so low-variance distant strata still matter.
    """
    losses: list[torch.Tensor] = []
    weights: list[torch.Tensor] = []
    for i in range(pred.shape[0]):
        w_i = pred.new_ones(()) if sample_weight is None else sample_weight[i]
        if float(w_i.detach().item()) <= 0.0:
            continue
        crop = _crop_hole_rect(pred, target, mask, i, min_size=2)
        if crop is None:
            continue
        p, t = crop
        terms: list[torch.Tensor] = []
        scales: list[torch.Tensor] = []
        for k in _strata_offsets(*p.shape):
            pk = torch.diagonal(p, offset=k)
            tk = torch.diagonal(t, offset=k)
            if pk.numel() < 2:
                continue  # single-element stratum has no spread to normalize by
            scale = 1.0 / (tk.detach().std(unbiased=False) + eps)
            terms.append((pk - tk).abs().mean() * scale)
            scales.append(scale)
        if not terms:
            continue
        total_scale = torch.stack(scales).sum().clamp_min(1e-8)
        losses.append(torch.stack(terms).sum() / total_scale)
        weights.append(w_i.to(dtype=pred.dtype))
    return _reduce_per_sample(losses, weights, pred)


def _insulation_profile(m: torch.Tensor, window: int) -> torch.Tensor:
    """Diamond insulation score along the diagonal of a square map ``(n, n)``."""
    n = m.shape[-1]
    kernel = m.new_ones(1, 1, window, window) / float(window * window)
    box = F.conv2d(m.view(1, 1, n, n), kernel)
    # box[j, j + window] averages rows [j, j+window) against cols [j+window, j+2*window)
    return torch.diagonal(box[0, 0], offset=window)


def insulation_loss(
    pred: torch.Tensor,
    target: torch.Tensor,
    mask: torch.Tensor,
    window: int = 8,
    sample_weight: torch.Tensor | None = None,
    hole_bboxes: HoleBBoxes | None = None,
) -> torch.Tensor:
    """L1 between insulation-score profiles of the hole crop (TAD boundary fidelity)."""
    has_hole, y0s, y1s, x0s, x1s = (
        extract_hole_bboxes(mask) if hole_bboxes is None else hole_bboxes
    )
    min_sz = 2 * window + 1
    by_size: dict[int, tuple[list[int], list[int]]] = {}
    for i in range(pred.shape[0]):
        if not has_hole[i]:
            continue
        a = max(y0s[i], x0s[i])
        b = min(y1s[i], x1s[i])
        s = b - a
        if s < min_sz:
            continue
        idxs, a_list = by_size.setdefault(s, ([], []))
        idxs.append(i)
        a_list.append(a)

    if not by_size:
        return pred.new_zeros(())

    kernel = pred.new_ones(1, 1, window, window) / float(window * window)
    loss_parts: list[torch.Tensor] = []
    weight_parts: list[torch.Tensor] = []
    for s, (idxs, a_list) in by_size.items():
        p_crop, t_crop, idx_t = _gather_crops(pred, target, idxs, a_list, a_list, s, s)
        box_p = F.conv2d(p_crop.unsqueeze(1), kernel)
        box_t = F.conv2d(t_crop.unsqueeze(1), kernel)
        prof_p = torch.diagonal(box_p[:, 0], offset=window, dim1=-2, dim2=-1)
        prof_t = torch.diagonal(box_t[:, 0], offset=window, dim1=-2, dim2=-1)
        loss_parts.append((prof_p - prof_t).abs().mean(dim=1))
        weight_parts.append(_sample_weights_for(sample_weight, idx_t, pred))

    all_losses = loss_parts[0] if len(loss_parts) == 1 else torch.cat(loss_parts, dim=0)
    all_weights = weight_parts[0] if len(weight_parts) == 1 else torch.cat(weight_parts, dim=0)
    w_sum = all_weights.sum()
    return torch.where(
        w_sum > 0.0,
        (all_losses * all_weights).sum() / w_sum.clamp_min(1.0),
        pred.new_zeros(()),
    )


_SOBEL_X = torch.tensor(
    [[-1.0, 0.0, 1.0], [-2.0, 0.0, 2.0], [-1.0, 0.0, 1.0]]
).view(1, 1, 3, 3)


def gradient_loss(
    pred: torch.Tensor,
    target: torch.Tensor,
    mask: torch.Tensor,
    sample_weight: torch.Tensor | None = None,
) -> torch.Tensor:
    """L1 on Sobel gradients inside the hole: sharpens loops/dots and the hole seam."""
    kx = _SOBEL_X.to(device=pred.device, dtype=pred.dtype)
    ky = kx.transpose(-1, -2)
    gx = F.conv2d(pred, kx, padding=1) - F.conv2d(target, kx, padding=1)
    gy = F.conv2d(pred, ky, padding=1) - F.conv2d(target, ky, padding=1)
    err = (gx.abs() + gy.abs()) * mask
    if sample_weight is None:
        return err.sum() / mask.sum().clamp_min(1.0)
    w = sample_weight.to(dtype=err.dtype)
    w_b = w.reshape(-1, *([1] * (err.ndim - 1)))
    per_sample_hole = mask.reshape(mask.shape[0], -1).sum(dim=1).clamp_min(1.0)
    denom = (per_sample_hole * w).sum()
    return torch.where(
        w.sum() > 0.0,
        (err * w_b).sum() / denom.clamp_min(1.0),
        pred.new_zeros(()),
    )


def spectral_loss(
    pred: torch.Tensor,
    target: torch.Tensor,
    mask: torch.Tensor,
    sample_weight: torch.Tensor | None = None,
) -> torch.Tensor:
    """L1 on ``rfft2`` magnitude of the hole crop; pairs with the FFC front-end."""
    losses: list[torch.Tensor] = []
    weights: list[torch.Tensor] = []
    for i in range(pred.shape[0]):
        w_i = pred.new_ones(()) if sample_weight is None else sample_weight[i]
        if float(w_i.detach().item()) <= 0.0:
            continue
        crop = _crop_hole_rect(pred, target, mask, i, min_size=4)
        if crop is None:
            continue
        p, t = crop
        with torch.autocast(device_type=p.device.type, enabled=False):
            fp = torch.fft.rfft2(p.float(), norm="ortho").abs()
            ft = torch.fft.rfft2(t.float(), norm="ortho").abs()
            losses.append((fp - ft).abs().mean().to(pred.dtype))
        weights.append(w_i.to(dtype=pred.dtype))
    return _reduce_per_sample(losses, weights, pred)


def _ssim_1ch(
    pred: torch.Tensor,
    target: torch.Tensor,
    data_range: float = 1.0,
) -> torch.Tensor:
    """Differentiable SSIM for a single ``(1,1,H,W)`` pair; returns scalar in ``[0,1]``."""
    c1 = (0.01 * data_range) ** 2
    c2 = (0.03 * data_range) ** 2
    mu_x = F.avg_pool2d(pred, 3, 1, 1)
    mu_y = F.avg_pool2d(target, 3, 1, 1)
    sigma_x = F.avg_pool2d(pred * pred, 3, 1, 1) - mu_x * mu_x
    sigma_y = F.avg_pool2d(target * target, 3, 1, 1) - mu_y * mu_y
    sigma_xy = F.avg_pool2d(pred * target, 3, 1, 1) - mu_x * mu_y
    num = (2 * mu_x * mu_y + c1) * (2 * sigma_xy + c2)
    den = (mu_x * mu_x + mu_y * mu_y + c1) * (sigma_x + sigma_y + c2)
    return (num / den.clamp_min(1e-8)).mean()


def _ssim_1ch_per_sample(
    pred: torch.Tensor,
    target: torch.Tensor,
    data_range: float = 1.0,
) -> torch.Tensor:
    """Differentiable SSIM for ``(B,1,H,W)``; returns ``(B,)`` scores in ``[0,1]``."""
    c1 = (0.01 * data_range) ** 2
    c2 = (0.03 * data_range) ** 2
    mu_x = F.avg_pool2d(pred, 3, 1, 1)
    mu_y = F.avg_pool2d(target, 3, 1, 1)
    sigma_x = F.avg_pool2d(pred * pred, 3, 1, 1) - mu_x * mu_x
    sigma_y = F.avg_pool2d(target * target, 3, 1, 1) - mu_y * mu_y
    sigma_xy = F.avg_pool2d(pred * target, 3, 1, 1) - mu_x * mu_y
    num = (2 * mu_x * mu_y + c1) * (2 * sigma_xy + c2)
    den = (mu_x * mu_x + mu_y * mu_y + c1) * (sigma_x + sigma_y + c2)
    return (num / den.clamp_min(1e-8)).mean(dim=(1, 2, 3))


def masked_ssim_loss(
    pred: torch.Tensor,
    target: torch.Tensor,
    mask: torch.Tensor,
    sample_weight: torch.Tensor | None = None,
    data_range: float = 1.0,
    hole_bboxes: HoleBBoxes | None = None,
) -> torch.Tensor:
    """``1 - SSIM`` on each sample's hole bbox; optional per-sample weights.

    Known pixels match under ``_compose``, so full-image SSIM is misleading —
    this crops to the hole so the structure signal tracks masked SSIM.
    """
    has_hole, y0s, y1s, x0s, x1s = (
        extract_hole_bboxes(mask) if hole_bboxes is None else hole_bboxes
    )
    valid_idx: list[int] = []
    valid_y0: list[int] = []
    valid_x0: list[int] = []
    shapes: set[tuple[int, int]] = set()
    for i in range(pred.shape[0]):
        if not has_hole[i]:
            continue
        ch = y1s[i] - y0s[i]
        cw = x1s[i] - x0s[i]
        valid_idx.append(i)
        valid_y0.append(y0s[i])
        valid_x0.append(x0s[i])
        shapes.add((ch, cw))

    if not valid_idx:
        return pred.new_zeros(())

    if len(shapes) == 1:
        ch, cw = next(iter(shapes))
        if ch >= 3 and cw >= 3:
            p_crop, t_crop, idx_t = _gather_crops(
                pred, target, valid_idx, valid_y0, valid_x0, ch, cw
            )
            w_v = _sample_weights_for(sample_weight, idx_t, pred)
            sample_loss = 1.0 - _ssim_1ch_per_sample(
                p_crop.unsqueeze(1), t_crop.unsqueeze(1), data_range=data_range
            )
            w_sum = w_v.sum()
            return torch.where(
                w_sum > 0.0,
                (sample_loss * w_v).sum() / w_sum.clamp_min(1.0),
                pred.new_zeros(()),
            )

    losses: list[torch.Tensor] = []
    weights: list[torch.Tensor] = []
    for i in valid_idx:
        w_i = pred.new_ones(()) if sample_weight is None else sample_weight[i]
        if float(w_i.detach().item()) <= 0.0:
            continue
        y0, y1, x0, x1 = y0s[i], y1s[i], x0s[i], x1s[i]
        if (y1 - y0) < 3 or (x1 - x0) < 3:
            hole = mask[i : i + 1]
            losses.append(masked_mse_loss(pred[i : i + 1], target[i : i + 1], hole))
        else:
            p = pred[i : i + 1, :, y0:y1, x0:x1]
            t = target[i : i + 1, :, y0:y1, x0:x1]
            losses.append(1.0 - _ssim_1ch(p, t, data_range=data_range))
        weights.append(w_i.to(dtype=pred.dtype))
    if not losses:
        return pred.new_zeros(())
    stacked = torch.stack(losses)
    w = torch.stack(weights)
    return (stacked * w).sum() / w.sum().clamp_min(1.0)


def _broadcast_sample_weight(
    sample_weight: torch.Tensor,
    like: torch.Tensor,
) -> torch.Tensor:
    """Reshape ``(B,)`` weights to broadcast over ``like``'s non-batch dims."""
    return sample_weight.reshape(-1, *([1] * (like.ndim - 1))).to(dtype=like.dtype)


def _weighted_mse(
    pred: torch.Tensor,
    target: torch.Tensor,
    sample_weight: torch.Tensor | None,
) -> torch.Tensor:
    """Element MSE; optional per-sample weights (DDP-safe when some weights are 0)."""
    if sample_weight is None:
        return F.mse_loss(pred, target)
    w = _broadcast_sample_weight(sample_weight, pred)
    err = (pred - target) ** 2
    return (err * w).sum() / w.expand_as(err).sum().clamp_min(1.0)


class AdversarialLoss(nn.Module):
    """LSGAN adversarial losses for generator and discriminator.

    Soft labels (e.g. ``real_label=0.9``, ``fake_label=0.1``) reduce D saturation
    when fakes are still weak.
    """

    def __init__(self, real_label: float = 1.0, fake_label: float = 0.0):
        super().__init__()
        self.real_label = float(real_label)
        self.fake_label = float(fake_label)

    def g_loss(
        self,
        fake_logits: torch.Tensor,
        sample_weight: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Generator loss: MSE of fake logits toward 1."""
        return _weighted_mse(fake_logits, torch.ones_like(fake_logits), sample_weight)

    def d_loss(
        self,
        real_logits: torch.Tensor,
        fake_logits: torch.Tensor,
        sample_weight: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Discriminator loss: real→``real_label``, fake→``fake_label``."""
        real_tgt = torch.full_like(real_logits, self.real_label)
        fake_tgt = torch.full_like(fake_logits, self.fake_label)
        real_loss = _weighted_mse(real_logits, real_tgt, sample_weight)
        fake_loss = _weighted_mse(fake_logits, fake_tgt, sample_weight)
        return 0.5 * (real_loss + fake_loss)

    def forward(
        self,
        fake_logits: torch.Tensor,
        real_logits: torch.Tensor | None = None,
        sample_weight: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """If ``real_logits`` is given, return D loss; otherwise G loss."""
        if real_logits is None:
            return self.g_loss(fake_logits, sample_weight)
        return self.d_loss(real_logits, fake_logits, sample_weight)


def feature_matching_loss(
    fake_feats: list[torch.Tensor],
    real_feats: list[torch.Tensor],
    sample_weight: torch.Tensor | None = None,
) -> torch.Tensor:
    """Mean per-layer L1 between D features on fake vs real; optional per-sample weights."""
    total = fake_feats[0].new_zeros(())
    for f, r in zip(fake_feats, real_feats):
        err = (f.float() - r.detach().float()).abs().flatten(1).mean(dim=1)
        if sample_weight is None:
            total = total + err.mean()
        else:
            w = sample_weight.to(err.dtype)
            total = total + (err * w).sum() / w.sum().clamp_min(1.0)
    return total / max(1, len(fake_feats))


def r1_penalty(
    real_logits: torch.Tensor,
    real_input: torch.Tensor,
) -> torch.Tensor:
    """R1 gradient penalty on D's real logits w.r.t. its input.

    Averaged per input element rather than summed, so one ``gamma`` works across
    image sizes. ``real_input`` must have ``requires_grad=True`` before the D forward.
    """
    grad = torch.autograd.grad(
        outputs=real_logits.sum(),
        inputs=real_input,
        create_graph=True,
    )[0]
    return grad.reshape(grad.shape[0], -1).pow(2).mean(dim=1).mean()


def adversarial_g_loss(
    fake_logits: torch.Tensor,
    sample_weight: torch.Tensor | None = None,
) -> torch.Tensor:
    """Generator adversarial loss (LSGAN): MSE of fake logits toward 1."""
    return AdversarialLoss().g_loss(fake_logits, sample_weight)


def adversarial_d_loss(
    real_logits: torch.Tensor,
    fake_logits: torch.Tensor,
    sample_weight: torch.Tensor | None = None,
    real_label: float = 1.0,
    fake_label: float = 0.0,
) -> torch.Tensor:
    """Discriminator adversarial loss (LSGAN) with optional soft labels."""
    return AdversarialLoss(real_label=real_label, fake_label=fake_label).d_loss(
        real_logits, fake_logits, sample_weight
    )
