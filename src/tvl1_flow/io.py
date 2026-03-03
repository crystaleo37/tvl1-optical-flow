"""Small I/O helpers for loading grayscale image/frame pairs."""

from __future__ import annotations

from pathlib import Path


import numpy as np

try:
    import imageio.v3 as iio
    import imageio.v2 as imageio
except Exception:  # pragma: no cover - optional dependency
    imageio = None


def _to_gray_float01(frame: np.ndarray) -> np.ndarray:
    arr = np.asarray(frame)
    if arr.ndim == 2:
        gray = arr
    elif arr.ndim == 3 and arr.shape[2] >= 3:
        rgb = arr[..., :3].astype(np.float64)
        gray = 0.2989 * rgb[..., 0] + 0.5870 * rgb[..., 1] + 0.1140 * rgb[..., 2]
    else:
        raise ValueError(f"Unsupported frame shape {arr.shape}")

    out = gray.astype(np.float64, copy=False)
    vmin = float(np.min(out))
    vmax = float(np.max(out))
    if np.issubdtype(arr.dtype, np.integer):
        max_dtype = float(np.iinfo(arr.dtype).max)
        if max_dtype > 0:
            out = out / max_dtype
    elif vmin < 0.0 or vmax > 1.0:
        span = vmax - vmin
        if span > 1e-12:
            out = (out - vmin) / span
        else:
            out = np.zeros_like(out)
    return np.clip(out, 0.0, 1.0)


def load_grayscale_image(path: str | Path) -> np.ndarray:
    """Load a single image as float64 grayscale in [0, 1]."""

    if imageio is None:
        raise ImportError("imageio is required for image loading. Install with: pip install imageio")
    frame = imageio.imread(Path(path))
    return _to_gray_float01(frame)


def load_frame_pair_from_folder(
    folder: str | Path,
    idx0: int = 0,
    idx1: int = 1,
) -> tuple[np.ndarray, np.ndarray, tuple[Path, Path]]:
    """Load two frames from a folder (sorted lexicographically by extension)."""

    folder_path = Path(folder)
    if not folder_path.exists():
        raise FileNotFoundError(f"Folder not found: {folder_path}")
    exts = ("*.png", "*.jpg", "*.jpeg", "*.bmp", "*.tif", "*.tiff")
    files: list[Path] = []
    for ext in exts:
        files.extend(folder_path.glob(ext))
    files = sorted(set(files))
    if len(files) <= max(idx0, idx1):
        raise ValueError(f"Not enough image files in {folder_path}; found {len(files)}")

    p0, p1 = files[idx0], files[idx1]
    return load_grayscale_image(p0), load_grayscale_image(p1), (p0, p1)


def load_frame_pair_from_video(
    video_path: str | Path,
    idx0: int = 0,
    idx1: int = 1,
) -> tuple[np.ndarray, np.ndarray]:
    """Load two frames from a video file as float64 grayscale in [0, 1]."""

    if imageio is None:
        raise ImportError(
            "imageio is required for video loading. Install with: pip install imageio imageio-ffmpeg"
        )
    if idx0 < 0 or idx1 < 0:
        raise ValueError(f"Frame indices must be non-negative, got {idx0}, {idx1}")

    reader = imageio.get_reader(str(video_path), format="ffmpeg")
    try:
        f0 = reader.get_data(idx0)
        f1 = reader.get_data(idx1)
        #f0 = iio.imread(video_path, index=idx0, plugin="ffmpeg")
        #f1 = iio.imread(video_path, index=idx1, plugin="ffmpeg")
    finally:
        reader.close()
    return _to_gray_float01(f0), _to_gray_float01(f1)
