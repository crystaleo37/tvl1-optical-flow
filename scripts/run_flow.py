"""Run TV-L1 optical flow on a frame pair and export reproducibility artifacts."""

from __future__ import annotations

import argparse
import importlib.metadata as importlib_metadata
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np

try:
    import imageio.v3 as iio_v3
except Exception:  # pragma: no cover - optional dependency at runtime
    iio_v3 = None


REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from tvl1_flow.io import load_frame_pair_from_folder, load_frame_pair_from_video  # noqa: E402
from tvl1_flow.metrics import photometric_error  # noqa: E402
from tvl1_flow.tvl1 import tvl1_multiscale  # noqa: E402
from tvl1_flow.viz import flow_to_hsv_rgb  # noqa: E402
from tvl1_flow.warp import warp_image  # noqa: E402


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run TV-L1 flow and export outputs.")
    parser.add_argument("--video", type=str, default=None, help="Path to input video.")
    parser.add_argument(
        "--frames",
        type=str,
        default=None,
        help="Folder containing frame0/frame1 images (png/jpg/jpeg).",
    )
    parser.add_argument("--idx0", type=int, default=0, help="First frame index for --video input.")
    parser.add_argument("--idx1", type=int, default=3, help="Second frame index for --video input.")
    parser.add_argument("--out", type=str, default="outputs/run1", help="Output folder path.")

    parser.add_argument("--levels", type=int, default=5, help="Number of pyramid levels.")
    parser.add_argument("--pyr_sigma", type=float, default=1.0, help="Pyramid Gaussian sigma.")
    parser.add_argument("--lambda_", type=float, default=40.0, help="TV-L1 data-term weight.")
    parser.add_argument("--theta", type=float, default=0.3, help="TV-L1 coupling parameter.")
    parser.add_argument("--tau", type=float, default=0.125, help="Dual ascent step.")
    parser.add_argument("--warps", type=int, default=5, help="Number of warps per level.")
    parser.add_argument("--outer", type=int, default=30, help="Outer iterations per warp.")
    parser.add_argument("--inner", type=int, default=10, help="Inner dual iterations per outer step.")
    args = parser.parse_args()
    if args.frames is None and args.video is None:
        parser.error("Provide input via --frames <DIR> or --video <PATH>.")
    return args


def _to_float64_gray01(image: np.ndarray, name: str) -> np.ndarray:
    arr = np.asarray(image)
    if arr.ndim != 2:
        raise ValueError(f"{name} must be grayscale with shape (H, W), got {arr.shape}.")
    arr = arr.astype(np.float64, copy=False)
    if np.min(arr) < -1e-9 or np.max(arr) > 1.0 + 1e-9:
        raise ValueError(
            f"{name} must be normalized to [0, 1], got range "
            f"{float(np.min(arr)):.6f}..{float(np.max(arr)):.6f}."
        )
    return np.clip(arr, 0.0, 1.0)


def _normalize01(image: np.ndarray) -> np.ndarray:
    arr = np.asarray(image, dtype=np.float64)
    vmin = float(np.min(arr))
    vmax = float(np.max(arr))
    if vmax - vmin <= 1e-12:
        return np.zeros_like(arr)
    return (arr - vmin) / (vmax - vmin)


def _save_gray(path: Path, image01: np.ndarray) -> None:
    arr = np.asarray(image01, dtype=np.float64)
    if arr.ndim != 2:
        raise ValueError(f"Expected grayscale image for save, got {arr.shape}.")
    arr = np.nan_to_num(arr, nan=0.0, posinf=1.0, neginf=0.0)
    arr = np.clip(arr, 0.0, 1.0)
    if iio_v3 is not None:
        iio_v3.imwrite(path, np.rint(arr * 255.0).astype(np.uint8))
        return

    try:
        import matplotlib.pyplot as plt
    except Exception as exc:  # pragma: no cover - optional dependency fallback
        raise ImportError("Need imageio.v3 or matplotlib to save images.") from exc
    plt.imsave(path, arr, cmap="gray", vmin=0.0, vmax=1.0)


def _save_rgb(path: Path, rgb: np.ndarray) -> None:
    arr = np.asarray(rgb)
    if arr.ndim != 3 or arr.shape[-1] != 3:
        raise ValueError(f"Expected RGB image for save, got {arr.shape}.")
    if arr.dtype != np.uint8:
        arr = np.clip(np.rint(arr), 0, 255).astype(np.uint8)
    if iio_v3 is not None:
        iio_v3.imwrite(path, arr)
        return

    try:
        import matplotlib.pyplot as plt
    except Exception as exc:  # pragma: no cover - optional dependency fallback
        raise ImportError("Need imageio.v3 or matplotlib to save images.") from exc
    plt.imsave(path, arr)


def _package_version(dist_name: str) -> str | None:
    try:
        return importlib_metadata.version(dist_name)
    except importlib_metadata.PackageNotFoundError:
        return None


def _load_inputs(args: argparse.Namespace) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    if args.frames:
        frames_dir = Path(args.frames)
        has_frame0 = any((frames_dir / f"frame0.{ext}").exists() for ext in ("png", "jpg", "jpeg"))
        has_frame1 = any((frames_dir / f"frame1.{ext}").exists() for ext in ("png", "jpg", "jpeg"))
        if not (has_frame0 and has_frame1):
            raise ValueError(
                "Expected --frames directory to contain frame0.(png/jpg/jpeg) "
                "and frame1.(png/jpg/jpeg)."
            )

        loaded = load_frame_pair_from_folder(args.frames)
        if len(loaded) == 3:
            i0, i1, frame_paths = loaded
            frame_paths_out = [str(frame_paths[0]), str(frame_paths[1])]
        else:
            i0, i1 = loaded  # type: ignore[misc]
            frame_paths_out = None
        input_info = {
            "video_path": None,
            "frames_dir": str(args.frames),
            "loaded_frame_paths": frame_paths_out,
            "idx0": int(args.idx0),
            "idx1": int(args.idx1),
        }
        return i0, i1, input_info

    if args.video:
        i0, i1 = load_frame_pair_from_video(args.video, args.idx0, args.idx1)
        input_info = {
            "video_path": str(args.video),
            "frames_dir": None,
            "loaded_frame_paths": None,
            "idx0": int(args.idx0),
            "idx1": int(args.idx1),
        }
        return i0, i1, input_info

    raise ValueError("Provide input via --frames <DIR> or --video <PATH>.")


def main() -> int:
    args = _parse_args()
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    i0_raw, i1_raw, input_info = _load_inputs(args)
    i0 = _to_float64_gray01(i0_raw, "I0")
    i1 = _to_float64_gray01(i1_raw, "I1")

    if i0.shape != i1.shape:
        raise ValueError(f"I0 and I1 must have identical shape, got {i0.shape} and {i1.shape}.")

    u = tvl1_multiscale(
        i0,
        i1,
        n_levels=args.levels,
        pyramid_sigma=args.pyr_sigma,
        lambda_=args.lambda_,
        theta=args.theta,
        tau=args.tau,
        n_warps=args.warps,
        n_outer=args.outer,
        n_inner=args.inner,
    )

    i1_w0 = warp_image(i1, np.zeros_like(u))
    i1_w = warp_image(i1, u)
    flow_hsv, _ = flow_to_hsv_rgb(u)
    err_before = photometric_error(i0, i1_w0)
    err_after = photometric_error(i0, i1_w)
    flow_mag = np.sqrt(u[..., 0] * u[..., 0] + u[..., 1] * u[..., 1])
    err_map = np.abs(i1_w - i0)

    improvement_pct = 0.0
    if err_before > 0.0:
        improvement_pct = 100.0 * (err_before - err_after) / err_before

    metrics = {
        "err_before": float(err_before),
        "err_after": float(err_after),
        "improvement_pct": float(improvement_pct),
        "mag_median": float(np.median(flow_mag)),
        "mag_p95": float(np.percentile(flow_mag, 95.0)),
        "mag_max": float(np.max(flow_mag)),
        "median_dx": float(np.median(u[..., 0])),
        "median_dy": float(np.median(u[..., 1])),
        "parameters": {
            "levels": int(args.levels),
            "pyr_sigma": float(args.pyr_sigma),
            "lambda_": float(args.lambda_),
            "theta": float(args.theta),
            "tau": float(args.tau),
            "warps": int(args.warps),
            "outer": int(args.outer),
            "inner": int(args.inner),
        },
        "input": input_info,
        "environment": {
            "python_executable": sys.executable,
            "python_version": sys.version,
            "numpy": np.__version__,
            "imageio": _package_version("imageio"),
            "imageio_ffmpeg": _package_version("imageio-ffmpeg"),
            "scipy": _package_version("scipy"),
        },
    }

    np.save(out_dir / "flow.npy", u)
    _save_gray(out_dir / "I0.png", i0)
    _save_gray(out_dir / "I1.png", i1)
    _save_gray(out_dir / "warp.png", i1_w)
    _save_gray(out_dir / "error.png", err_map)
    _save_gray(out_dir / "mag.png", _normalize01(flow_mag))
    _save_rgb(out_dir / "flow_hsv.png", flow_hsv)

    with (out_dir / "metrics.json").open("w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)

    print(
        f"err_before={err_before:.6f} err_after={err_after:.6f} "
        f"improvement_pct={improvement_pct:.2f}% "
        f"median_dx={metrics['median_dx']:.4f} median_dy={metrics['median_dy']:.4f} "
        f"mag_p95={metrics['mag_p95']:.4f}"
    )
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as exc:
        print(f"Error: {exc}", file=sys.stderr)
        raise SystemExit(1)
