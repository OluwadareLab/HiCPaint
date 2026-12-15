import hashlib
import os
import threading
import time
from concurrent.futures import ProcessPoolExecutor
from typing import List, Optional, Sequence, Tuple

import cv2
import multiprocessing as mp
import numpy as np
import torch
from torch.utils.data import Dataset

try:
    from skimage.feature import canny as _sk_canny
except Exception:  # pragma: no cover - optional dependency fallback
    _sk_canny = None

_EPSILON = 1e-8
_ALT_TRIPLET_ROOT = "/mnt/data/hc078/hicinterpolate/timeseries/new_triplets"


def _as_2d(array: np.ndarray) -> np.ndarray:
    values = np.asarray(array, dtype=np.float32)
    values = np.nan_to_num(values, nan=0.0, posinf=0.0, neginf=0.0)
    values = np.squeeze(values)
    if values.ndim == 3 and values.shape[0] == 1:
        values = values[0]
    if values.ndim == 3 and values.shape[-1] == 1:
        values = values[..., 0]
    if values.ndim != 2:
        raise ValueError(f"Expected 2D Hi-C map, got shape {array.shape}")
    return values


def normalize_hic(array: np.ndarray, clip_pct: float = 99.5) -> np.ndarray:
    """log1p then per-map percentile scale to [0, 1]. Returns float32 HxW.

    Zero counts stay at 0 (not a far-negative log value), so dropouts don't
    dominate the dynamic range.
    """
    values = np.log1p(np.clip(_as_2d(array), 0.0, None))
    high = float(np.percentile(values, clip_pct))
    if high > _EPSILON:
        values = values / high
    else:
        values = np.zeros_like(values)
    return np.clip(values, 0.0, 1.0).astype(np.float32)


def zero_fraction(array: np.ndarray) -> float:
    return float(np.mean(_as_2d(array) <= 0.0))


def _pick_map_in_dir(directory: str) -> Optional[str]:
    """Return ``img.npy`` if present, otherwise ``img2.npy`` if present."""
    img = os.path.join(directory, "img.npy")
    if os.path.isfile(img):
        return img
    img2 = os.path.join(directory, "img2.npy")
    if os.path.isfile(img2):
        return img2
    return None


def locate_map_file(path: str, img_dir: Optional[str] = None) -> str:
    """Find a loadable map for a resolved path, probing only when needed.

    Directory records are stored as ``.../img.npy``. If that file is missing,
    try ``img2.npy`` in the same directory, then the alternate roots used by
    the previous resolver.
    """
    if os.path.isfile(path):
        return path

    directory = os.path.dirname(path) if path.endswith(".npy") else path
    found = _pick_map_in_dir(directory)
    if found is not None:
        return found

    roots: List[str] = []
    rel: Optional[str] = None
    if img_dir:
        roots.append(img_dir)
        alt = img_dir.replace("hc0783.unt.ad.unt.edu", "hc0783@unt.ad.unt.edu")
        if alt not in roots:
            roots.append(alt)
        base = img_dir.rstrip(os.sep)
        prefix = base + os.sep
        if directory.startswith(prefix):
            rel = directory[len(prefix) :]
        else:
            abs_base = os.path.abspath(base)
            abs_dir = os.path.abspath(directory)
            abs_prefix = abs_base + os.sep
            if abs_dir.startswith(abs_prefix):
                rel = os.path.relpath(abs_dir, abs_base)
    if _ALT_TRIPLET_ROOT not in roots:
        roots.append(_ALT_TRIPLET_ROOT)

    if rel is not None:
        for root in roots:
            found = _pick_map_in_dir(os.path.join(root, rel))
            if found is not None:
                return found
    else:
        rewritten = directory.replace("hc0783.unt.ad.unt.edu", "hc0783@unt.ad.unt.edu")
        if rewritten != directory:
            found = _pick_map_in_dir(rewritten)
            if found is not None:
                return found
    return path


def load_hic_array(path: str, img_dir: Optional[str] = None) -> np.ndarray:
    """Load a Hi-C ``.npy`` map, falling back only if ``img.npy`` is absent."""
    try:
        return np.load(path)
    except FileNotFoundError:
        if os.path.basename(path) != "img.npy":
            raise
        located = locate_map_file(path, img_dir)
        if located == path:
            raise
        return np.load(located)


def _sparse_keep_chunk(
    item: Tuple[Sequence[str], float, Optional[str]],
) -> List[bool]:
    paths, max_zero_frac, img_dir = item
    kept: List[bool] = []
    for path in paths:
        kept.append(zero_fraction(load_hic_array(path, img_dir)) <= max_zero_frac)
    return kept


def make_diagonal_mask(
    height: int, width: int, size: int, rng: np.random.Generator
) -> np.ndarray:
    """Random square hole constrained to the main diagonal. 1 = hole."""
    if size > min(height, width):
        raise ValueError(f"Mask size {size} exceeds image {height}x{width}")
    span_y = height - size
    span_x = width - size
    fraction = float(rng.random())
    top = int(round(span_y * fraction))
    left = int(round(span_x * fraction))
    mask = np.zeros((height, width), dtype=np.float32)
    mask[top : top + size, left : left + size] = 1.0
    return mask


MASK_PLACEMENTS = ("diagonal", "random", "mixed")


def make_random_mask(
    height: int, width: int, size: int, rng: np.random.Generator
) -> np.ndarray:
    """Random square hole anywhere (independent row/col offsets). 1 = hole."""
    if size > min(height, width):
        raise ValueError(f"Mask size {size} exceeds image {height}x{width}")
    top = int(rng.integers(0, height - size + 1))
    left = int(rng.integers(0, width - size + 1))
    mask = np.zeros((height, width), dtype=np.float32)
    mask[top : top + size, left : left + size] = 1.0
    return mask


def make_mask(
    height: int,
    width: int,
    size: int,
    rng: np.random.Generator,
    placement: str = "mixed",
) -> np.ndarray:
    """Hole mask by ``placement``: diagonal | random | mixed (50/50)."""
    if placement not in MASK_PLACEMENTS:
        raise ValueError(
            f"mask placement must be one of {MASK_PLACEMENTS}, got {placement!r}"
        )
    if placement == "mixed":
        placement = "diagonal" if rng.random() < 0.5 else "random"
    if placement == "diagonal":
        return make_diagonal_mask(height, width, size, rng)
    return make_random_mask(height, width, size, rng)


def make_canny_edge(gray01: np.ndarray, sigma: float = 3.0) -> np.ndarray:
    """Canny edges from [0,1] gray map -> float32 HxW in {0,1}."""
    u8 = np.clip(gray01 * 255.0, 0, 255).astype(np.uint8)
    if _sk_canny is not None:
        try:
            return _sk_canny(gray01, sigma=sigma).astype(np.float32)
        except Exception:
            pass
    blured = cv2.GaussianBlur(u8, ksize=(7, 7), sigmaX=sigma, sigmaY=sigma)
    edge = (
        cv2.Canny(blured, threshold1=int(25.5), threshold2=int(51.0)).astype(np.float32)
        / 255.0
    )
    return edge


def make_hough_line(
    gray01: np.ndarray,
    edge: Optional[np.ndarray] = None,
    threshold: int = 40,
    min_line_length: int = 20,
    max_line_gap: int = 8,
) -> np.ndarray:
    """Probabilistic Hough lines from Canny edges -> float32 HxW in {0,1}."""
    if edge is None:
        edge = make_canny_edge(gray01)
    u8 = np.clip(edge * 255.0, 0, 255).astype(np.uint8)
    lines = cv2.HoughLinesP(
        u8,
        rho=1,
        theta=np.pi / 180.0,
        threshold=int(threshold),
        minLineLength=int(min_line_length),
        maxLineGap=int(max_line_gap),
    )
    out = np.zeros(gray01.shape[:2], dtype=np.float32)
    if lines is not None:
        for x1, y1, x2, y2 in lines[:, 0]:
            cv2.line(out, (int(x1), int(y1)), (int(x2), int(y2)), 1.0, 1)
    return out


def make_shi_tomasi_dots(
    gray01: np.ndarray,
    max_corners: int = 256,
    quality_level: float = 0.01,
    min_distance: float = 8.0,
) -> np.ndarray:
    """Shi-Tomasi corners as binary dots -> float32 HxW in {0,1}."""
    u8 = np.clip(gray01 * 255.0, 0, 255).astype(np.uint8)
    corners = cv2.goodFeaturesToTrack(
        u8,
        maxCorners=int(max_corners),
        qualityLevel=float(quality_level),
        minDistance=float(min_distance),
        useHarrisDetector=False,
    )
    out = np.zeros(gray01.shape[:2], dtype=np.float32)
    if corners is not None:
        for x, y in corners[:, 0]:
            xi, yi = int(round(x)), int(round(y))
            if 0 <= yi < out.shape[0] and 0 <= xi < out.shape[1]:
                out[yi, xi] = 1.0
    return out


def _to_1c(arr: np.ndarray) -> torch.Tensor:
    values = np.asarray(arr)
    if values.dtype != np.float32 or not values.flags.c_contiguous:
        values = np.ascontiguousarray(values, dtype=np.float32)
    return torch.from_numpy(values).unsqueeze(0)


def dataloader_worker_init(_worker_id: int) -> None:
    """Prevent OpenCV/PyTorch intra-op thread oversubscription inside DataLoader workers."""
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    os.environ.setdefault("MKL_NUM_THREADS", "1")
    try:
        cv2.setNumThreads(0)
    except Exception:
        pass
    torch.set_num_threads(1)


class ImageDataset(Dataset):
    def __init__(
        self,
        image_paths: List[str],
        mask_size: int = 64,
        edge_sigma: float = 3.0,
        line_band: float = 8.0,
        seed: int = 42,
        deterministic_masks: bool = False,
        image_size: Optional[int] = None,
        mask_placement: str = "mixed",
        img_dir: Optional[str] = None,
        cache_dir: Optional[str] = None,
    ):
        if mask_placement not in MASK_PLACEMENTS:
            raise ValueError(
                f"mask_placement must be one of {MASK_PLACEMENTS}, got {mask_placement!r}"
            )
        self.image_paths = image_paths
        self.mask_size = mask_size
        self.mask_placement = mask_placement
        self.edge_sigma = edge_sigma
        self.line_band = line_band  # kept for API compat; unused (Hough replaces it)
        self.seed = seed
        self.deterministic_masks = deterministic_masks
        self.image_size = image_size
        self.img_dir = img_dir
        self.cache_dir = cache_dir or None
        self._epoch_rng = np.random.default_rng(seed)

    def __len__(self):
        return len(self.image_paths)

    def set_epoch(self, epoch: int):
        self._epoch_rng = np.random.default_rng(self.seed + epoch * 10007)

    def _cache_path(self, path: str) -> Optional[str]:
        if not self.cache_dir:
            return None
        key_src = f"{path}|{self.edge_sigma:.6g}|{self.image_size or 0}"
        digest = hashlib.sha1(key_src.encode("utf-8")).hexdigest()[:24]
        return os.path.join(self.cache_dir, digest[:2], f"{digest}.bin")

    def _load_static_features(
        self, path: str
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        cpath = self._cache_path(path)
        if cpath is not None and os.path.isfile(cpath):
            try:
                with open(cpath, "rb") as fid:
                    raw = fid.read()
                h_est = self.image_size or int(round(((len(raw) * 8) / 35.0) ** 0.5))
                n_pix = h_est * h_est
                gray_bytes = n_pix * 4
                bit_bytes = (3 * n_pix + 7) // 8
                if len(raw) == gray_bytes + bit_bytes and h_est > 0:
                    gray = np.frombuffer(raw, dtype=np.float32, count=n_pix).reshape(
                        h_est, h_est
                    ).copy()
                    bits = np.unpackbits(
                        np.frombuffer(raw, dtype=np.uint8, offset=gray_bytes)
                    )[: 3 * n_pix].reshape(3, h_est, h_est)
                    edge_full = bits[0].astype(np.float32)
                    line_full = bits[1].astype(np.float32)
                    dot_full = bits[2].astype(np.float32)
                    return gray, edge_full, line_full, dot_full
            except OSError:
                pass

        gray = normalize_hic(load_hic_array(path, self.img_dir))
        if self.image_size is not None and gray.shape != (
            self.image_size,
            self.image_size,
        ):
            raise ValueError(
                f"{path}: expected {self.image_size}x{self.image_size}, got {gray.shape}"
            )
        edge_full = make_canny_edge(gray, sigma=self.edge_sigma)
        line_full = make_hough_line(gray, edge=edge_full)
        dot_full = make_shi_tomasi_dots(gray)

        if cpath is not None and gray.shape[0] == gray.shape[1]:
            try:
                os.makedirs(os.path.dirname(cpath), exist_ok=True)
                packed_bits = np.packbits(
                    np.stack(
                        [edge_full > 0.5, line_full > 0.5, dot_full > 0.5], axis=0
                    ).astype(np.uint8)
                )
                tmp = f"{cpath}.{os.getpid()}.{threading.get_ident()}.tmp"
                with open(tmp, "wb") as fid:
                    fid.write(np.ascontiguousarray(gray, dtype=np.float32).tobytes())
                    fid.write(packed_bits.tobytes())
                os.replace(tmp, cpath)
            except OSError:
                pass

        return gray, edge_full, line_full, dot_full

    def __getitem__(self, idx):
        path = self.image_paths[idx]
        gray, edge_full, line_full, dot_full = self._load_static_features(path)

        if self.deterministic_masks:
            rng = np.random.default_rng(self.seed + idx)
        else:
            rng = self._epoch_rng

        h, w = gray.shape
        mask = make_mask(h, w, self.mask_size, rng, self.mask_placement)
        keep = 1.0 - mask
        masked = gray * keep
        edge = edge_full * keep
        line = line_full * keep
        dot = dot_full * keep

        return {
            "gt": _to_1c(gray),
            "mask": _to_1c(mask),
            "masked": _to_1c(masked),
            "edge": _to_1c(edge),
            "line": _to_1c(line),
            "dot": _to_1c(dot),
        }


class CustomDataset:
    def __init__(self, record_file: str, img_dir: str):
        self.record_file = record_file
        self.img_dir = img_dir

    def _resolve_entry(self, entry: str) -> str:
        """Resolve a record line to a loadable ``.npy`` path.

        Records may list ``.npy`` files or sample directories that contain
        ``img.npy`` / ``img2.npy``. Directory records were previously dropped,
        which left the train split empty and made ``RandomSampler`` fail with
        ``num_samples=0`` in non-distributed mode.

        Directory records resolve to ``img.npy`` without a filesystem probe.
        Missing ``img.npy`` files fall back to ``img2.npy`` or alternate roots
        when the map is loaded.
        """
        if entry.endswith(".npy"):
            if os.path.isabs(entry):
                return entry
            return os.path.join(self.img_dir, entry)

        directory = entry if os.path.isabs(entry) else os.path.join(self.img_dir, entry)
        return os.path.join(directory, "img.npy")

    def _prep_paths(self) -> List[str]:
        with open(self.record_file, "r") as fid:
            lines = [line.strip() for line in fid if line.strip()]

        paths = []
        for entry in lines:
            path = self._resolve_entry(entry)
            if entry.endswith(".npy") or path.endswith(".npy"):
                paths.append(path)
        return paths

    @staticmethod
    def _subset_paths(
        paths: List[str],
        seed: int,
        subset_fraction: float = 1.0,
    ) -> List[str]:
        """Keep a seeded random subset of ``paths`` by fraction."""
        n = len(paths)
        if n == 0:
            return paths
        frac = float(subset_fraction)
        if not (0.0 < frac <= 1.0):
            raise ValueError(f"subset_fraction must be in (0, 1], got {frac}")
        n_keep = n if frac >= 1.0 else max(1, int(round(n * frac)))
        if n_keep >= n:
            return list(paths)
        rng = np.random.default_rng(seed)
        idx = rng.choice(n, size=n_keep, replace=False)
        idx.sort()
        return [paths[i] for i in idx]

    def _scan_sparse(self, paths: List[str], max_zero_frac: float) -> List[str]:
        """Keep maps whose zero fraction is at most ``max_zero_frac``."""
        if not paths:
            return paths
        workers = max(1, min(32, os.cpu_count() or 1))
        if len(paths) < 256 or workers == 1:
            flags = _sparse_keep_chunk((paths, max_zero_frac, self.img_dir))
            return [path for path, keep in zip(paths, flags) if keep]

        chunk = 512
        jobs = [
            (paths[i : i + chunk], max_zero_frac, self.img_dir)
            for i in range(0, len(paths), chunk)
        ]
        flags: List[bool] = []
        ctx = mp.get_context("spawn")
        with ProcessPoolExecutor(max_workers=workers, mp_context=ctx) as pool:
            for part in pool.map(_sparse_keep_chunk, jobs, chunksize=1):
                flags.extend(part)
        return [path for path, keep in zip(paths, flags) if keep]

    def _sparse_cache_signature(self, paths: Sequence[str]) -> str:
        """Fingerprint record contents and metadata for every resolved input map."""
        digest = hashlib.sha256()
        digest.update(b"hicpaint-sparse-cache-v2\0")
        digest.update(os.path.realpath(os.path.abspath(self.img_dir)).encode("utf-8"))
        digest.update(b"\0")
        with open(self.record_file, "rb") as fid:
            for chunk in iter(lambda: fid.read(1024 * 1024), b""):
                digest.update(chunk)

        for path in paths:
            resolved = path
            try:
                os.stat(path)
            except FileNotFoundError:
                if os.path.basename(path) == "img.npy":
                    resolved = locate_map_file(path, self.img_dir)
            resolved = os.path.realpath(resolved)
            digest.update(b"\0")
            digest.update(resolved.encode("utf-8"))
            try:
                stat = os.stat(resolved)
            except FileNotFoundError:
                digest.update(b"\0missing")
            else:
                digest.update(f"\0{stat.st_size}:{stat.st_mtime_ns}".encode("ascii"))
        return digest.hexdigest()

    def _filter_sparse(
        self, paths: List[str], max_zero_frac: float, cache_signature: str
    ) -> List[str]:
        """Drop overly sparse maps, reusing only cache entries with matching inputs."""
        if max_zero_frac >= 1.0 or not paths:
            return paths
        cache = f"{self.record_file}.zf{max_zero_frac:g}.keep"
        header = f"# hicpaint-sparse-cache-v2 {cache_signature}"
        if os.path.isfile(cache):
            with open(cache, "r", encoding="utf-8") as fid:
                first = fid.readline().rstrip("\n")
                keep = (
                    {line.strip() for line in fid if line.strip()}
                    if first == header
                    else set()
                )
            if first == header:
                kept = []
                for path in paths:
                    if path in keep:
                        kept.append(path)
                        continue
                    if os.path.basename(path) == "img.npy":
                        sibling = os.path.join(os.path.dirname(path), "img2.npy")
                        if sibling in keep:
                            kept.append(path)
                return kept
        kept = self._scan_sparse(paths, max_zero_frac)
        tmp = f"{cache}.{os.getpid()}.tmp"
        try:
            with open(tmp, "w", encoding="utf-8") as fid:
                fid.write(header + "\n")
                if kept:
                    fid.write("\n".join(kept) + "\n")
            os.replace(tmp, cache)
        except OSError:
            pass
        return kept

    def get_dataset(
        self,
        mask_size: int = 64,
        edge_sigma: float = 3.0,
        line_band: float = 8.0,
        seed: int = 42,
        deterministic_masks: bool = False,
        image_size: Optional[int] = None,
        augment: bool = False,
        subset_fraction: float = 1.0,
        mask_placement: str = "mixed",
        max_zero_frac: float = 0.5,
        verbose: bool = True,
        cache_dir: Optional[str] = None,
    ) -> ImageDataset:
        del augment  # reserved; flips not applied to structured Hi-C yet
        t0 = time.perf_counter()
        zf = float(max_zero_frac)
        prepared = self._prep_paths()
        prepared_count = len(prepared)
        signature = self._sparse_cache_signature(prepared)
        cache_header = f"# hicpaint-paths-cache-v2 {signature}"
        paths_cache = f"{self.record_file}.zf{zf:g}.paths.cache"
        filtered: Optional[List[str]] = None
        if os.path.isfile(paths_cache):
            with open(paths_cache, "r", encoding="utf-8") as fid:
                first = fid.readline().rstrip("\n")
                if first == cache_header:
                    filtered = [line.strip() for line in fid if line.strip()]
                    sparse_mode = "cache"

        if filtered is None:
            filtered = self._filter_sparse(prepared, zf, signature)
            sparse_mode = "off" if zf >= 1.0 else "scan"
            tmp = f"{paths_cache}.{os.getpid()}.tmp"
            try:
                with open(tmp, "w", encoding="utf-8") as fid:
                    fid.write(cache_header + "\n")
                    if filtered:
                        fid.write("\n".join(filtered) + "\n")
                os.replace(tmp, paths_cache)
            except OSError:
                pass

        paths = self._subset_paths(
            filtered,
            seed=seed,
            subset_fraction=subset_fraction,
        )
        if verbose:
            total_desc = f"{prepared_count:,} -> " if prepared_count is not None else ""
            print(
                f"Dataset {os.path.basename(self.record_file)}: "
                f"{total_desc}{len(filtered):,} valid -> {len(paths):,} used "
                f"(sparse={sparse_mode}, {time.perf_counter() - t0:.1f}s)",
                flush=True,
            )
        return ImageDataset(
            image_paths=paths,
            mask_size=mask_size,
            edge_sigma=edge_sigma,
            line_band=line_band,
            seed=seed,
            deterministic_masks=deterministic_masks,
            image_size=image_size,
            mask_placement=mask_placement,
            img_dir=self.img_dir,
            cache_dir=cache_dir,
        )
