from __future__ import annotations

import os
from dataclasses import dataclass, fields, is_dataclass
from pathlib import Path
from typing import Any, Dict, Optional, Union, get_args, get_origin, get_type_hints

from omegaconf import OmegaConf

DEFAULT_CONFIG_PATH = Path(__file__).resolve().parent / "config.yaml"


@dataclass
class DirConfig:
    data: str
    image: str
    model_state: str
    output: str
    out_folder_name: str = ""


@dataclass
class FileConfig:
    dataset_dict: str
    train_records: str
    val_records: str
    test_records: str
    model: str
    test_hic_map: str
    val_metrics: str
    num_visualization_samples: int
    train_val_loss_plot: str
    log: str


@dataclass
class DataConfig:
    batch_size: int = 64
    mask_size: int = 64
    mask_placement: str = "mixed"
    num_workers: int = 8
    seed: int = 42
    subset_fraction: float = 1.0
    max_zero_frac: float = 0.5
    cache_features: bool = True
    cache_dir: str = ""


@dataclass
class TrainingConfig:
    grad_accum_steps: int = 2
    max_steps: int = 100000
    early_eval_step: int = 0
    val_loss_every: int = 1000
    val_sample_every: int = 0
    eval_batch_size: int = 128
    val_loss_samples: int = 1000
    val_loss_timesteps: int = 3
    val_sample_count: int = 1000
    val_bench_fraction: float = 0.25
    val_bench_ddim_samples: int = 1000
    val_sample_steps: int = 25
    val_grid_every: int = 10000
    save_every: int = 1000
    eval_every: Optional[int] = None
    log_every: int = 50
    lr: float = 2.0e-4
    min_lr: float = 1.0e-6
    weight_decay: float = 0.02
    warmup_steps: int = 3000
    grad_clip: float = 1.0
    patience: int = 8
    early_stop_min_steps: int = 15000
    early_stop_min_delta: float = 1.0e-4
    ema_decay: float = 0.9995
    use_amp: bool = True
    use_compile: bool = True
    run_final_eval: bool = False
    min_snr_gamma: float = 0.0
    high_t_bias: float = 0.5
    zero_hole_prob: float = 0.25
    charbonnier_weight: float = 1.0
    charbonnier_eps: float = 1.0e-3
    strat_weight: float = 0.5
    insulation_weight: float = 0.25
    insulation_window: int = 8
    grad_weight: float = 0.05
    dist_weight: float = 0.0
    spectral_weight: float = 0.0
    struct_t_max_frac: float = 1.0
    adv_weight: float = 0.05
    adv_mse_threshold: float = 0.4
    adv_t_max_frac: float = 1.0
    fm_weight: float = 0.0
    d_lr: float = 1.0e-4
    adv_real_label: float = 0.9
    adv_fake_label: float = 0.1
    d_r1_gamma: float = 10.0
    d_r1_every: int = 16
    ssim_weight: float = 0.1
    ssim_mse_threshold: float = 0.5
    ssim_t_max_frac: float = 1.0
    x0_l1_weight: float = 0.0
    x0_l1_t_max_frac: float = 0.3
    best_selection: str = "optimal"
    best_min_step: int = 0
    select_top_k: int = 5
    best_hicrep_weight: float = 0.25
    best_ssim_weight: float = 0.25
    best_psnr_weight: float = 0.25
    best_fid_weight: float = 0.25
    best_hicrep_scale: float = 1.0
    best_ssim_scale: float = 1.0
    best_psnr_scale: float = 40.0
    best_fid_scale: float = 400.0


@dataclass
class ModelConfig:
    image_size: int = 256
    patch_size: int = 8
    hidden_size: int = 512
    depth: int = 4
    num_heads: int = 8
    dropout: float = 0.1
    structure_depth: int = 2
    ffc_blocks: int = 4
    ffc_ratio_global: float = 0.5
    ffc_downsample: int = 1
    lg_blocks: int = 2
    lg_window: int = 4
    lg_pool: int = 4
    stem_channels: int = 64
    mid_channels: int = 64
    conv_head_blocks: int = 2
    mask_attn_bias: float = 4.0
    use_structure: bool = True
    ffc_use_fourier: bool = True
    use_ffc_skip: bool = False
    use_diag_dist: bool = False
    prediction: str = "x0"
    learn_sigma: bool = False
    num_timesteps: int = 1000


@dataclass
class InferenceConfig:
    split: str = "val"
    batch_size: int = 4
    num_samples: int = 0
    t: int = -1
    sample_steps: int = 1
    save_npy: bool = False
    viz_per_chromosome: int = 2
    viz_name: str = "inference_grid.png"


@dataclass
class Config:
    device: str
    dir: DirConfig
    file: FileConfig
    data: DataConfig
    training: TrainingConfig
    model: ModelConfig
    inference: InferenceConfig


def _from_dict(cls: type, data: Any) -> Any:
    """Recursively build a dataclass (or list of dataclasses) from a nested dict."""
    if data is None:
        return None
    if not is_dataclass(cls):
        return data
    if not isinstance(data, dict):
        raise TypeError(f"Expected dict for {cls.__name__}, got {type(data).__name__}")
    hints = get_type_hints(cls)
    kwargs: Dict[str, Any] = {}
    for f in fields(cls):
        if f.name not in data:
            continue
        value = data[f.name]
        nested = hints.get(f.name, f.type)
        origin = get_origin(nested)
        if origin is Union:
            args = [a for a in get_args(nested) if a is not type(None)]
            nested = args[0] if len(args) == 1 else nested
            origin = get_origin(nested)
        if is_dataclass(nested) and isinstance(value, dict):
            kwargs[f.name] = _from_dict(nested, value)
        elif origin is list:
            item_type = get_args(nested)[0] if get_args(nested) else None
            if item_type is not None and is_dataclass(item_type) and isinstance(value, list):
                kwargs[f.name] = [_from_dict(item_type, v) for v in value]
            else:
                kwargs[f.name] = value
        else:
            kwargs[f.name] = value
    return cls(**kwargs)


def _apply_out_folder_name(raw: Any, out_folder_name: Optional[str] = None) -> None:
    """Append ``dir.out_folder_name`` (or CLI override) to ``dir.output`` before resolving."""
    if not OmegaConf.is_dict(raw) or raw.get("dir") is None:
        return
    if out_folder_name is not None:
        folder = str(out_folder_name).strip()
        raw.dir.out_folder_name = folder
    else:
        folder = str(OmegaConf.select(raw, "dir.out_folder_name", default="") or "").strip()
        raw.dir.out_folder_name = folder
    if not folder:
        return
    folder_path = Path(folder)
    if folder_path.is_absolute() or ".." in folder_path.parts or folder in (".", "./"):
        raise ValueError(
            f"dir.out_folder_name must be a relative subfolder name, got {folder!r}"
        )
    base_output = os.path.normpath(str(OmegaConf.select(raw, "dir.output")))
    new_output = os.path.join(base_output, *folder_path.parts)
    raw_model_state = raw.dir.get("model_state")
    if isinstance(raw_model_state, str) and "${dir.output}" not in raw_model_state:
        resolved_ms = os.path.normpath(str(OmegaConf.select(raw, "dir.model_state")))
        if resolved_ms == base_output or resolved_ms.startswith(base_output + os.sep):
            rel_ms = os.path.relpath(resolved_ms, base_output)
            raw.dir.model_state = (
                new_output if rel_ms == "." else os.path.join(new_output, rel_ms)
            )
    raw.dir.output = new_output


def load_config(
    path: Union[str, Path, None] = None,
    out_folder_name: Optional[str] = None,
) -> Config:
    """Load and resolve ``config.yaml`` (OmegaConf ``${...}`` interpolation)."""
    cfg_path = Path(path) if path is not None else DEFAULT_CONFIG_PATH
    raw = OmegaConf.load(str(cfg_path))
    _apply_out_folder_name(raw, out_folder_name=out_folder_name)
    resolved = OmegaConf.to_container(raw, resolve=True)
    if not isinstance(resolved, dict):
        raise TypeError(f"Config root must be a mapping, got {type(resolved)}")
    return _from_dict(Config, resolved)


def config_to_train_defaults(cfg: Config) -> Dict[str, Any]:
    """Flat argparse defaults for ``train_lib.parse_args``."""
    return {
        "device": cfg.device,
        "record_prefix": cfg.dir.data,
        "train_records": cfg.file.train_records,
        "val_records": cfg.file.val_records,
        "test_records": cfg.file.test_records,
        "img_dir": cfg.dir.image,
        "output_dir": cfg.dir.output,
        "out_folder_name": cfg.dir.out_folder_name,
        "checkpoint_dir": cfg.dir.model_state,
        "log_path": cfg.file.log,
        "val_metrics_csv": cfg.file.val_metrics,
        "loss_plot": cfg.file.train_val_loss_plot,
        "num_visualization_samples": cfg.file.num_visualization_samples,
        "grad_accum_steps": cfg.training.grad_accum_steps,
        "max_steps": cfg.training.max_steps,
        "early_eval_step": cfg.training.early_eval_step,
        "val_loss_every": (
            cfg.training.eval_every
            if cfg.training.eval_every is not None
            else cfg.training.val_loss_every
        ),
        "val_sample_every": cfg.training.val_sample_every,
        "eval_batch_size": cfg.training.eval_batch_size,
        "val_loss_samples": cfg.training.val_loss_samples,
        "val_loss_timesteps": cfg.training.val_loss_timesteps,
        "val_sample_count": cfg.training.val_sample_count,
        "val_bench_fraction": cfg.training.val_bench_fraction,
        "val_bench_ddim_samples": cfg.training.val_bench_ddim_samples,
        "val_sample_steps": cfg.training.val_sample_steps,
        "val_grid_every": cfg.training.val_grid_every,
        "log_every": cfg.training.log_every,
        "batch_size": cfg.data.batch_size,
        "lr": cfg.training.lr,
        "min_lr": cfg.training.min_lr,
        "weight_decay": cfg.training.weight_decay,
        "warmup_steps": cfg.training.warmup_steps,
        "grad_clip": cfg.training.grad_clip,
        "patience": cfg.training.patience,
        "early_stop_min_steps": cfg.training.early_stop_min_steps,
        "early_stop_min_delta": cfg.training.early_stop_min_delta,
        "save_every": cfg.training.save_every,
        "ema_decay": cfg.training.ema_decay,
        "use_amp": cfg.training.use_amp,
        "use_compile": cfg.training.use_compile,
        "run_final_eval": cfg.training.run_final_eval,
        "min_snr_gamma": cfg.training.min_snr_gamma,
        "high_t_bias": cfg.training.high_t_bias,
        "zero_hole_prob": cfg.training.zero_hole_prob,
        "charbonnier_weight": cfg.training.charbonnier_weight,
        "charbonnier_eps": cfg.training.charbonnier_eps,
        "strat_weight": cfg.training.strat_weight,
        "insulation_weight": cfg.training.insulation_weight,
        "insulation_window": cfg.training.insulation_window,
        "grad_weight": cfg.training.grad_weight,
        "dist_weight": cfg.training.dist_weight,
        "spectral_weight": cfg.training.spectral_weight,
        "struct_t_max_frac": cfg.training.struct_t_max_frac,
        "adv_weight": cfg.training.adv_weight,
        "adv_mse_threshold": cfg.training.adv_mse_threshold,
        "adv_t_max_frac": cfg.training.adv_t_max_frac,
        "fm_weight": cfg.training.fm_weight,
        "d_lr": cfg.training.d_lr,
        "adv_real_label": cfg.training.adv_real_label,
        "adv_fake_label": cfg.training.adv_fake_label,
        "d_r1_gamma": cfg.training.d_r1_gamma,
        "d_r1_every": cfg.training.d_r1_every,
        "ssim_weight": cfg.training.ssim_weight,
        "ssim_mse_threshold": cfg.training.ssim_mse_threshold,
        "ssim_t_max_frac": cfg.training.ssim_t_max_frac,
        "x0_l1_weight": cfg.training.x0_l1_weight,
        "x0_l1_t_max_frac": cfg.training.x0_l1_t_max_frac,
        "best_selection": cfg.training.best_selection,
        "best_min_step": cfg.training.best_min_step,
        "select_top_k": cfg.training.select_top_k,
        "best_hicrep_weight": cfg.training.best_hicrep_weight,
        "best_psnr_weight": cfg.training.best_psnr_weight,
        "best_ssim_weight": cfg.training.best_ssim_weight,
        "best_fid_weight": cfg.training.best_fid_weight,
        "best_hicrep_scale": cfg.training.best_hicrep_scale,
        "best_ssim_scale": cfg.training.best_ssim_scale,
        "best_psnr_scale": cfg.training.best_psnr_scale,
        "best_fid_scale": cfg.training.best_fid_scale,
        "num_timesteps": cfg.model.num_timesteps,
        "image_size": cfg.model.image_size,
        "mask_size": cfg.data.mask_size,
        "mask_placement": cfg.data.mask_placement,
        "subset_fraction": cfg.data.subset_fraction,
        "max_zero_frac": cfg.data.max_zero_frac,
        "cache_features": cfg.data.cache_features,
        "cache_dir": cfg.data.cache_dir,
        "patch_size": cfg.model.patch_size,
        "hidden_size": cfg.model.hidden_size,
        "depth": cfg.model.depth,
        "num_heads": cfg.model.num_heads,
        "dropout": cfg.model.dropout,
        "structure_depth": cfg.model.structure_depth,
        "ffc_blocks": cfg.model.ffc_blocks,
        "ffc_ratio_global": cfg.model.ffc_ratio_global,
        "ffc_downsample": cfg.model.ffc_downsample,
        "lg_blocks": cfg.model.lg_blocks,
        "lg_window": cfg.model.lg_window,
        "lg_pool": cfg.model.lg_pool,
        "stem_channels": cfg.model.stem_channels,
        "mid_channels": cfg.model.mid_channels,
        "conv_head_blocks": cfg.model.conv_head_blocks,
        "mask_attn_bias": cfg.model.mask_attn_bias,
        "use_structure": cfg.model.use_structure,
        "ffc_use_fourier": cfg.model.ffc_use_fourier,
        "use_ffc_skip": cfg.model.use_ffc_skip,
        "use_diag_dist": cfg.model.use_diag_dist,
        "prediction": cfg.model.prediction,
        "infer_t": cfg.inference.t,
        "sample_steps": cfg.inference.sample_steps,
        "learn_sigma": cfg.model.learn_sigma,
        "num_workers": cfg.data.num_workers,
        "seed": cfg.data.seed,
    }


def config_to_test_defaults(cfg: Config) -> Dict[str, Any]:
    """Flat argparse defaults for ``test_lib.parse_args``."""
    split = str(cfg.inference.split).strip().lower()
    if split not in ("train", "val", "test"):
        raise ValueError(f"inference.split must be train|val|test, got {split!r}")
    split_records = {
        "train": cfg.file.train_records,
        "val": cfg.file.val_records,
        "test": cfg.file.test_records,
    }
    return {
        "checkpoint": cfg.file.model,
        "dataset_dict": cfg.file.dataset_dict,
        "train_records": cfg.file.train_records,
        "val_records": cfg.file.val_records,
        "test_records": cfg.file.test_records,
        "record_file": split_records[split],
        "img_dir": cfg.dir.image,
        "output_dir": cfg.file.test_hic_map,
        "out_folder_name": cfg.dir.out_folder_name,
        "device": cfg.device,
        "batch_size": cfg.inference.batch_size,
        "num_workers": cfg.data.num_workers,
        "num_samples": cfg.inference.num_samples,
        "seed": cfg.data.seed,
        "mask_size": cfg.data.mask_size,
        "mask_placement": cfg.data.mask_placement,
        "subset_fraction": cfg.data.subset_fraction,
        "max_zero_frac": cfg.data.max_zero_frac,
        "cache_features": cfg.data.cache_features,
        "cache_dir": cfg.data.cache_dir,
        "use_compile": cfg.training.use_compile,
        "image_size": cfg.model.image_size,
        "patch_size": cfg.model.patch_size,
        "hidden_size": cfg.model.hidden_size,
        "depth": cfg.model.depth,
        "num_heads": cfg.model.num_heads,
        "structure_depth": cfg.model.structure_depth,
        "ffc_blocks": cfg.model.ffc_blocks,
        "ffc_ratio_global": cfg.model.ffc_ratio_global,
        "ffc_downsample": cfg.model.ffc_downsample,
        "lg_blocks": cfg.model.lg_blocks,
        "lg_window": cfg.model.lg_window,
        "lg_pool": cfg.model.lg_pool,
        "stem_channels": cfg.model.stem_channels,
        "mid_channels": cfg.model.mid_channels,
        "conv_head_blocks": cfg.model.conv_head_blocks,
        "mask_attn_bias": cfg.model.mask_attn_bias,
        "use_structure": cfg.model.use_structure,
        "ffc_use_fourier": cfg.model.ffc_use_fourier,
        "use_ffc_skip": cfg.model.use_ffc_skip,
        "use_diag_dist": cfg.model.use_diag_dist,
        "num_timesteps": cfg.model.num_timesteps,
        "prediction": cfg.model.prediction,
        "infer_t": cfg.inference.t,
        "sample_steps": cfg.inference.sample_steps,
        "learn_sigma": cfg.model.learn_sigma,
        "save_npy": cfg.inference.save_npy,
        "viz_per_chromosome": cfg.inference.viz_per_chromosome,
        "viz_name": cfg.inference.viz_name,
        "split": split,
    }
