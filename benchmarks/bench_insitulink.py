"""Reproducible end-to-end GPU/CPU benchmark for InSituLink and StrainLink.

Measures end-to-end execution (input validation/prep + H2D/D2H transfer +
kernel compute + host output assembly) on discrete GPU (CuPy CUDA and
PyOpenCL FP64) vs CPU (NumPy/SciPy float64), along with numerical parity
(MaxAbsErr / MaxRelErr vs CPU).
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path
import statistics
import sys
import time
from typing import Any
from unittest.mock import patch

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from insitulink.gpu_backend import (  # noqa: E402
    batched_elastic_xcorr_dt,
    batched_shape_xcorr,
    fit_peaks_batch_gpu,
    get_gpu_backend,
    get_pyfai_method,
)
from insitulink.numerics import sample_channel, sample_channel_arrays  # noqa: E402
from insitulink.preview import fit_peak  # noqa: E402


def _err_metrics(got: np.ndarray, ref: np.ndarray) -> tuple[float, float]:
    got_a = np.asarray(got, dtype=np.float64)
    ref_a = np.asarray(ref, dtype=np.float64)
    finite = np.isfinite(got_a) & np.isfinite(ref_a)
    if np.any(np.isfinite(got_a) != np.isfinite(ref_a)):
        return float("inf"), float("inf")
    if not np.any(finite):
        return 0.0, 0.0
    diff = np.abs(got_a[finite] - ref_a[finite])
    max_abs = float(np.max(diff))
    denom = np.maximum(np.abs(ref_a[finite]), 1e-30)
    max_rel = float(np.max(diff / denom))
    return max_abs, max_rel


def _time_repeats(fn, repeats: int, *, sync_cupy: bool = False) -> tuple[Any, list[float]]:
    out = fn()  # Warmup (includes JIT/OpenCL cache build outside timed repeats)
    if sync_cupy:
        import cupy as cp

        cp.cuda.runtime.deviceSynchronize()
    times_ms: list[float] = []
    for _ in range(repeats):
        t0 = time.perf_counter()
        out = fn()
        if sync_cupy:
            import cupy as cp

            cp.cuda.runtime.deviceSynchronize()
        t1 = time.perf_counter()
        times_ms.append((t1 - t0) * 1000.0)
    return out, times_ms


def _bench_exposure_stats(repeats: int, backends: list[str]) -> list[dict[str, Any]]:
    rng = np.random.default_rng(202601)
    n_src = 20_000
    n_exp = 2_000
    t = np.cumsum(rng.uniform(0.004, 0.012, n_src))
    y = 120.0 + 2.5 * t + 8.0 * np.sin(0.35 * t)
    starts = np.linspace(float(t[10]), float(t[-1]) - 5.0, n_exp)
    ends = starts + 0.45

    results: dict[str, dict[str, Any]] = {}
    for backend in backends:
        out, times_ms = _time_repeats(
            lambda b=backend: sample_channel_arrays(
                t, y, starts, ends, offset_s=0.1, kind="continuous", max_gap_s=1.0, device=b
            ),
            repeats,
            sync_cupy=(backend == "cupy"),
        )
        results[backend] = {"out": out, "times_ms": times_ms}

    ref = results["cpu"]["out"]
    rows = []
    cpu_med = statistics.median(results["cpu"]["times_ms"])
    for backend in backends:
        out = results[backend]["out"]
        times_ms = results[backend]["times_ms"]
        med = statistics.median(times_ms)
        if not np.array_equal(out["valid"], ref["valid"]):
            max_abs, max_rel = float("inf"), float("inf")
        else:
            max_abs, max_rel = _err_metrics(out["mean"], ref["mean"])
        rows.append(
            {
                "workload": "batched_exposure_stats (20000x2000)",
                "backend": backend,
                "median_ms": med,
                "mean_ms": statistics.mean(times_ms),
                "min_ms": min(times_ms),
                "max_ms": max(times_ms),
                "speedup": cpu_med / med if med > 0 else 0.0,
                "max_abs_err": max_abs,
                "max_rel_err": max_rel,
            }
        )
    return rows


def _bench_shape_xcorr(repeats: int, backends: list[str]) -> list[dict[str, Any]]:
    rng = np.random.default_rng(202602)
    load_t = np.linspace(0.0, 250.0, 5001)
    load_y = np.where(load_t < 30.0, 0.0, 15.0 * (load_t - 30.0)) + rng.normal(0.0, 0.05, load_t.size)
    feat_t = np.linspace(5.0, 200.0, 600)
    feat_y = np.interp(feat_t + 4.5, load_t, load_y) * 1e-4
    shifts = np.linspace(-25.0, 25.0, 2001)

    results: dict[str, dict[str, Any]] = {}
    for backend in backends:
        out, times_ms = _time_repeats(
            lambda b=backend: batched_shape_xcorr(
                feat_t, feat_y, 10.0, 180.0, shifts, load_t, load_y, "continuous", 0.5, device=b
            ),
            repeats,
            sync_cupy=(backend == "cupy"),
        )
        results[backend] = {"out": out, "times_ms": times_ms}

    ref = results["cpu"]["out"]
    cpu_med = statistics.median(results["cpu"]["times_ms"])
    rows = []
    for backend in backends:
        out = results[backend]["out"]
        times_ms = results[backend]["times_ms"]
        med = statistics.median(times_ms)
        max_abs, max_rel = _err_metrics(out, ref)
        rows.append(
            {
                "workload": "batched_shape_xcorr (2001 shifts)",
                "backend": backend,
                "median_ms": med,
                "mean_ms": statistics.mean(times_ms),
                "min_ms": min(times_ms),
                "max_ms": max(times_ms),
                "speedup": cpu_med / med if med > 0 else 0.0,
                "max_abs_err": max_abs,
                "max_rel_err": max_rel,
            }
        )
    return rows


def _bench_elastic_xcorr(repeats: int, backends: list[str]) -> list[dict[str, Any]]:
    t_force = np.linspace(0.0, 200.0, 4001)
    force = np.clip((t_force - 25.0) * 18.0, 0.0, 900.0) + 2.0 * np.sin(0.5 * np.maximum(0.0, t_force - 25.0))
    t_e = np.linspace(0.0, 120.0, 400)
    eps = (np.clip((t_e + 4.5 - 25.0) * 18.0, 0.0, 900.0) + 2.0 * np.sin(0.5 * np.maximum(0.0, t_e + 4.5 - 25.0))) * 1e-5
    de = np.diff(eps)
    dt_grid = np.linspace(-20.0, 20.0, 4001)

    results: dict[str, dict[str, Any]] = {}
    for backend in backends:
        out, times_ms = _time_repeats(
            lambda b=backend: batched_elastic_xcorr_dt(
                t_e, de, t_force, force, dt_grid, min_points=8, device=b
            ),
            repeats,
            sync_cupy=(backend == "cupy"),
        )
        results[backend] = {"out": out, "times_ms": times_ms}

    ref_s, ref_n = results["cpu"]["out"]
    cpu_med = statistics.median(results["cpu"]["times_ms"])
    rows = []
    for backend in backends:
        out_s, out_n = results[backend]["out"]
        times_ms = results[backend]["times_ms"]
        med = statistics.median(times_ms)
        if not np.array_equal(out_n, ref_n):
            max_abs, max_rel = float("inf"), float("inf")
        else:
            max_abs, max_rel = _err_metrics(out_s, ref_s)
        rows.append(
            {
                "workload": "batched_elastic_xcorr_dt (4001 dt)",
                "backend": backend,
                "median_ms": med,
                "mean_ms": statistics.mean(times_ms),
                "min_ms": min(times_ms),
                "max_ms": max(times_ms),
                "speedup": cpu_med / med if med > 0 else 0.0,
                "max_abs_err": max_abs,
                "max_rel_err": max_rel,
            }
        )
    return rows


def _bench_fit_peaks(repeats: int, has_cupy: bool) -> list[dict[str, Any]]:
    rng = np.random.default_rng(202603)
    n_spec = 256
    n_pts = 128
    x = np.linspace(1.88, 2.12, n_pts)
    window = {"lower": 1.90, "upper": 2.10}
    spectra: list[tuple[np.ndarray, np.ndarray]] = []
    for i in range(n_spec):
        c = 2.0 + (i - n_spec / 2) * 5e-5
        z = (x - c) / 0.018
        prof = 120.0 * (0.4 / (1.0 + 4.0 * z * z) + 0.6 * np.exp(-4.0 * np.log(2.0) * z * z))
        y = 10.0 + 2.0 * (x - 2.0) + prof + rng.normal(0.0, 0.15, n_pts)
        spectra.append((x, y))

    def _cpu_fit():
        return [fit_peak(xi, yi, window, snr_min=5.0) for xi, yi in spectra]

    ref, cpu_times = _time_repeats(_cpu_fit, repeats, sync_cupy=False)
    cpu_med = statistics.median(cpu_times)
    rows = [
        {
            "workload": "fit_peaks_batch_gpu (256x128)",
            "backend": "cpu",
            "median_ms": cpu_med,
            "mean_ms": statistics.mean(cpu_times),
            "min_ms": min(cpu_times),
            "max_ms": max(cpu_times),
            "speedup": 1.0,
            "max_abs_err": 0.0,
            "max_rel_err": 0.0,
        }
    ]
    if has_cupy:
        def _cupy_fit():
            fits = fit_peaks_batch_gpu(spectra, window, snr_min=5.0, device="cupy")
            assert fits is not None
            return [
                f if f is not None else fit_peak(spectra[idx][0], spectra[idx][1], window, snr_min=5.0)
                for idx, f in enumerate(fits)
            ]

        got, cp_times = _time_repeats(_cupy_fit, repeats, sync_cupy=True)
        cp_med = statistics.median(cp_times)
        ref_c = np.array([r["center"] if r["status"] == "valid" else np.nan for r in ref], dtype=np.float64)
        got_c = np.array([r["center"] if r["status"] == "valid" else np.nan for r in got], dtype=np.float64)
        max_abs, max_rel = _err_metrics(got_c, ref_c)
        rows.append(
            {
                "workload": "fit_peaks_batch_gpu (256x128)",
                "backend": "cupy",
                "median_ms": cp_med,
                "mean_ms": statistics.mean(cp_times),
                "min_ms": min(cp_times),
                "max_ms": max(cp_times),
                "speedup": cpu_med / cp_med if cp_med > 0 else 0.0,
                "max_abs_err": max_abs,
                "max_rel_err": max_rel,
            }
        )
    return rows


def _verify_small_cpu_routing() -> dict[str, Any]:
    t = np.linspace(0.0, 10.0, 32)
    y = np.sin(t)
    starts = np.linspace(0.5, 8.0, 8)
    ends = starts + 0.5
    with patch("insitulink.numerics.batched_exposure_stats") as mocked_gpu:
        rows = sample_channel(t, y, starts, ends, device="auto")
        sample_called_gpu = mocked_gpu.called
    fits_small = fit_peaks_batch_gpu([(t, y)] * 4, {"lower": 1.0, "upper": 9.0}, device="auto")
    return {
        "sample_channel_32x8_routed_to_cpu": (not sample_called_gpu) and len(rows) == 8,
        "fit_peaks_4_spectra_routed_to_cpu": fits_small is None,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Benchmark InSituLink / StrainLink GPU vs CPU kernels.")
    parser.add_argument("--repeats", type=int, default=5, help="Number of timed repetitions per workload/backend")
    args = parser.parse_args(argv)
    if args.repeats < 1:
        raise SystemExit("--repeats must be >= 1")

    os.environ.pop("INSITULINK_DEVICE", None)
    os.environ.pop("STRAINLINK_DEVICE", None)
    os.environ.pop("SYNRAD_GPU", None)

    cupy_info = get_gpu_backend("cupy")
    opencl_info = get_gpu_backend("opencl")
    pyfai_method = get_pyfai_method("auto")
    backends = ["cpu", "cupy", "opencl"]

    print("=== InSituLink / StrainLink Hardware & Backend Probe ===")
    print(f"CuPy   : {cupy_info.device_name} (VRAM free={cupy_info.vram_free_bytes / 1024**3:.2f} GiB / total={cupy_info.vram_total_bytes / 1024**3:.2f} GiB)")
    print(f"OpenCL : {opencl_info.platform_name} / {opencl_info.device_name} (CUs={opencl_info.compute_units}, fp64={opencl_info.supports_fp64}, unified={opencl_info.host_unified_memory})")
    print(f"pyFAI  : {pyfai_method}")
    print(f"Repeats: {args.repeats}")
    print()

    all_rows: list[dict[str, Any]] = []
    all_rows.extend(_bench_exposure_stats(args.repeats, backends))
    all_rows.extend(_bench_shape_xcorr(args.repeats, backends))
    all_rows.extend(_bench_elastic_xcorr(args.repeats, backends))
    all_rows.extend(_bench_fit_peaks(args.repeats, has_cupy=(cupy_info.backend == "cupy")))

    header = (
        f"{'Workload':<36} | {'Backend':<7} | {'Median(ms)':>10} | {'Mean(ms)':>9} | "
        f"{'Min(ms)':>8} | {'Max(ms)':>8} | {'Speedup':>8} | {'MaxAbsErr':>10} | {'MaxRelErr':>10}"
    )
    print(header)
    print("-" * len(header))
    for r in all_rows:
        print(
            f"{r['workload']:<36} | {r['backend']:<7} | {r['median_ms']:>10.3f} | {r['mean_ms']:>9.3f} | "
            f"{r['min_ms']:>8.3f} | {r['max_ms']:>8.3f} | {r['speedup']:>7.2f}x | "
            f"{r['max_abs_err']:>10.2e} | {r['max_rel_err']:>10.2e}"
        )

    routing = _verify_small_cpu_routing()
    print()
    print("Small-workload auto CPU routing:", routing)
    if not all(routing.values()):
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
