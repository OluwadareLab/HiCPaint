from __future__ import annotations

from typing import Any, Dict, Optional, Tuple

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, DistributedSampler

from src.data_loader.load_data import dataloader_worker_init


def resolve_device(requested_device: str, require_cuda: bool = False) -> torch.device:
    """Resolve torch.device, failing fast when CUDA is required but unavailable."""
    req = str(requested_device or "cuda").strip()
    if req.lower().startswith("cuda"):
        if torch.cuda.is_available():
            return torch.device(req)
        if require_cuda:
            raise RuntimeError(
                f"CUDA device {req!r} was requested but torch.cuda.is_available() is False. "
                "Verify GPU/driver availability or pass --device cpu / --allow-cpu."
            )
        return torch.device("cpu")
    return torch.device(req)


def enable_fast_cuda(device: torch.device) -> None:
    """Enable TF32 tensor-core math and cuDNN benchmark on CUDA without altering logic."""
    if device.type != "cuda":
        return
    torch.set_float32_matmul_precision("high")
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.backends.cudnn.benchmark = True


def compile_dit_stages(raw_model: nn.Module) -> bool:
    """Compile heavy DiT/FFC/conv_head submodules in-place.

    Leaving ``decoder`` and ``hole_refine`` uncompiled keeps ``_adaptive_adv_lambda``
    differentiating only through the output head instead of the whole trunk, and
    in-place ``.compile()`` preserves ``state_dict()`` key names for EMA/checkpoints.
    """
    if not hasattr(torch, "compile"):
        return False
    for attr in ("ffc_encoder", "structure_ffc_encoder", "final_layer", "conv_head"):
        sub = getattr(raw_model, attr, None)
        if sub is not None:
            sub.compile()
    for list_attr in ("structure_blocks", "blocks", "cross_blocks", "lg_stage"):
        lst = getattr(raw_model, list_attr, None)
        if lst is not None:
            for blk in lst:
                blk.compile()
    return True


def make_dataloader(
    dataset,
    batch_size: int,
    shuffle: bool,
    num_workers: int,
    drop_last: bool,
    sampler: Optional[DistributedSampler] = None,
    pin_memory: Optional[bool] = None,
) -> DataLoader:
    """Create a DataLoader with pinned memory (when CUDA is available) and persistent workers."""
    use_pin_memory = False if pin_memory is False else torch.cuda.is_available()
    loader_kwargs: Dict[str, Any] = {
        "batch_size": int(batch_size),
        "shuffle": bool(shuffle) and sampler is None and len(dataset) > 0,
        "sampler": sampler,
        "num_workers": int(num_workers),
        "pin_memory": use_pin_memory,
        "drop_last": bool(drop_last),
    }
    if int(num_workers) > 0:
        loader_kwargs["persistent_workers"] = True
        loader_kwargs["prefetch_factor"] = 4
        loader_kwargs["worker_init_fn"] = dataloader_worker_init
    return DataLoader(dataset, **loader_kwargs)


def prepare_batch(
    batch: Dict[str, torch.Tensor],
    device: torch.device,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Move a dataloader batch to ``device`` and concatenate structure channels."""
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
