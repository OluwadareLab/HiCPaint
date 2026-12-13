from __future__ import annotations

import copy
from typing import Any, Dict, List, Optional, Tuple

import torch
import torch.nn as nn

from .distributed import unwrap_model


class ModelEma:
    """Exponential moving average of model weights, used for eval and checkpoints.

    Diffusion samples from averaged weights are markedly more stable than from the
    raw optimizer trajectory. Buffers are copied, not averaged.
    """

    def __init__(
        self,
        model: nn.Module,
        decay: float = 0.9995,
        warmup: bool = True,
    ):
        self.decay = float(decay)
        self.warmup = bool(warmup)
        self.num_updates = 0
        self.module = copy.deepcopy(unwrap_model(model)).eval()
        for p in self.module.parameters():
            p.requires_grad_(False)
        self._cached_src_id: Optional[int] = None
        self._float_same: Tuple[List[torch.Tensor], List[torch.Tensor]] = ([], [])
        self._float_cast: List[Tuple[torch.Tensor, torch.Tensor]] = []
        self._other: List[Tuple[torch.Tensor, torch.Tensor]] = []

    def current_decay(self) -> float:
        """Return effective EMA decay after optional warmup ramp."""
        if not self.warmup:
            return self.decay
        return min(self.decay, (1.0 + self.num_updates) / (10.0 + self.num_updates))

    def _build_cache(self, raw_model: nn.Module) -> None:
        src_sd = raw_model.state_dict()
        dst_sd = self.module.state_dict()
        same_src: List[torch.Tensor] = []
        same_dst: List[torch.Tensor] = []
        cast_pairs: List[Tuple[torch.Tensor, torch.Tensor]] = []
        other_pairs: List[Tuple[torch.Tensor, torch.Tensor]] = []
        for key, dst in dst_sd.items():
            src = src_sd[key]
            if dst.dtype.is_floating_point:
                if src.dtype == dst.dtype:
                    same_src.append(src)
                    same_dst.append(dst)
                else:
                    cast_pairs.append((src, dst))
            else:
                other_pairs.append((src, dst))
        self._float_same = (same_src, same_dst)
        self._float_cast = cast_pairs
        self._other = other_pairs
        self._cached_src_id = id(raw_model)

    @torch.no_grad()
    def update(self, model: nn.Module, step: Optional[int] = None) -> None:
        if step is not None:
            self.num_updates = int(step)
        else:
            self.num_updates += 1
        decay = self.current_decay()
        raw_model = unwrap_model(model)
        if self._cached_src_id != id(raw_model):
            self._build_cache(raw_model)

        same_src, same_dst = self._float_same
        if same_dst:
            torch._foreach_mul_(same_dst, decay)
            torch._foreach_add_(same_dst, same_src, alpha=1.0 - decay)
        for src, dst in self._float_cast:
            dst.mul_(decay).add_(src.detach().to(dst.dtype), alpha=1.0 - decay)
        for src, dst in self._other:
            dst.copy_(src.detach())

    def state_dict(self) -> Dict[str, Any]:
        return self.module.state_dict()

    def load_state_dict(self, state: Dict[str, Any]) -> None:
        self.module.load_state_dict(state)

    def to(self, device: torch.device) -> "ModelEma":
        self.module.to(device)
        self._cached_src_id = None
        return self
