"""Default-on discrete GPU acceleration with graceful multi-core CPU fallback.

Supports NVIDIA CUDA (CuPy float64), NVIDIA/discrete OpenCL (PyOpenCL cl_khr_fp64),
and pyFAI OpenCL azimuthal integration while strictly avoiding integrated GPUs
with unified host memory (such as AMD Radeon gfx1036) when discrete GPUs exist.
"""

from __future__ import annotations

from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
import os
import threading
from typing import Any
import warnings

import numpy as np

_DEVICE_OVERRIDE: ContextVar[str | None] = ContextVar("insitulink_device_override", default=None)

_CPU_TOKENS = frozenset({"0", "false", "no", "off", "cpu", "none", "disable", "disabled"})
_AUTO_TOKENS = frozenset({"1", "true", "yes", "on", "auto", "gpu"})
_CUDA_TOKENS = frozenset({"cuda", "cupy"})
_OPENCL_TOKENS = frozenset({"opencl", "cl"})
_VALID_KINDS = frozenset({"continuous", "step"})
_CL_CACHE_MAX = 8
_CL_CACHE_LOCK = threading.RLock()
_CUPY_LOCK = threading.RLock()
_PYFAI_OPENCL_LOCK = threading.RLock()


def _is_oom_error(exc: BaseException) -> bool:
    """Return True only for CUDA/OpenCL/host out-of-memory allocation errors."""
    if isinstance(exc, MemoryError):
        return True
    try:
        import pyopencl as cl
    except ImportError:
        return False
    if isinstance(exc, cl.MemoryError):
        return True
    if isinstance(exc, cl.Error):
        status_code = getattr(cl, "status_code", None)
        if status_code is None:
            return False
        oom_codes = {
            code
            for name in ("MEM_OBJECT_ALLOCATION_FAILURE", "OUT_OF_RESOURCES", "OUT_OF_HOST_MEMORY")
            if (code := getattr(status_code, name, None)) is not None
        }
        code = getattr(exc, "code", None)
        return code is not None and code in oom_codes
    return False


@contextmanager
def pyfai_opencl_lock():
    """Serialize pyFAI OpenCL integrator execution across concurrent threads."""
    with _PYFAI_OPENCL_LOCK:
        yield


def _as_1d_f64(values: Any, name: str) -> np.ndarray:
    arr = np.ascontiguousarray(values, dtype=np.float64)
    if arr.ndim != 1:
        raise ValueError(f"{name} must be a 1D array, got shape {arr.shape}")
    return arr


def _validate_kind_and_gap(kind: str, gap: float) -> tuple[bool, float]:
    if kind not in _VALID_KINDS:
        raise ValueError(f"kind must be 'continuous' or 'step', got {kind!r}")
    gap_f = float(gap)
    if np.isnan(gap_f) or gap_f < 0.0:
        raise ValueError(f"gap must be nonnegative and not NaN, got {gap!r}")
    return kind == "step", gap_f


@dataclass(frozen=True)
class GPUBackendInfo:
    backend: str  # "cupy", "opencl", or "cpu"
    device_name: str
    platform_name: str = ""
    platform_index: int | None = None
    device_index: int | None = None
    vendor_id: int = 0
    compute_units: int = 0
    vram_total_bytes: int = 0
    vram_free_bytes: int = 0
    host_unified_memory: bool = False
    supports_fp64: bool = True


@contextmanager
def device_context(device: str | None):
    """Temporarily override compute device selection without mutating inputs."""
    if device is not None:
        resolve_device_preference(device)
    token = _DEVICE_OVERRIDE.set(device)
    try:
        yield
    finally:
        _DEVICE_OVERRIDE.reset(token)


def active_device_override() -> str | None:
    """Return the active device_context override, if any."""
    return _DEVICE_OVERRIDE.get()


def auto_cpu_workers(max_workers: int = 8) -> int:
    """Choose a balanced I/O & CPU worker count for multi-core workstations."""
    cores = os.cpu_count() or 4
    return max(2, min(int(max_workers), cores // 2))


def resolve_device_preference(device: str | None = None) -> str:
    """Resolve user/context/env device preference; default is 'auto' (GPU on)."""
    raw = device
    if raw is None:
        raw = _DEVICE_OVERRIDE.get()
    if raw is None:
        for env_name in ("INSITULINK_DEVICE", "STRAINLINK_DEVICE", "SYNRAD_GPU"):
            val = os.environ.get(env_name)
            if val is not None and val.strip():
                raw = val
                break
    if raw is None:
        return "auto"
    if not isinstance(raw, str):
        raise TypeError(f"device must be a string or None, got {type(raw).__name__}")
    token = raw.strip().lower()
    if not token:
        raise ValueError("device must be a non-empty string")
    if token in _CPU_TOKENS:
        return "cpu"
    if token in _AUTO_TOKENS:
        return "auto"
    if token in _CUDA_TOKENS:
        return "cupy"
    if token in _OPENCL_TOKENS:
        return "opencl"
    raise ValueError(
        f"Unsupported device {raw!r}; expected 'auto', 'gpu', 'cuda', 'cupy', 'opencl', or 'cpu'"
    )


def score_opencl_device(platform: Any, device: Any) -> tuple[int, int, int, int, int]:
    """Rank discrete NVIDIA GPUs first; never rank iGPUs by shared RAM size."""
    plat_name = str(getattr(platform, "name", "") or "").upper()
    dev_name = str(getattr(device, "name", "") or "").upper()
    vendor_id = int(getattr(device, "vendor_id", 0) or 0)
    unified = bool(getattr(device, "host_unified_memory", False))
    cu = int(getattr(device, "max_compute_units", 0) or 0)
    mem = int(getattr(device, "global_mem_size", 0) or 0)

    is_nvidia = (
        vendor_id == 0x10DE
        or "NVIDIA" in plat_name
        or "NVIDIA" in dev_name
        or "RTX" in dev_name
        or "GEFORCE" in dev_name
        or "TESLA" in dev_name
        or "QUADRO" in dev_name
    )
    is_igpu_name = "GFX1036" in dev_name or "RADEON(TM) GRAPHICS" in dev_name or "UHD GRAPHICS" in dev_name
    is_discrete = (not unified) and (not is_igpu_name) and (cu > 2 or is_nvidia)
    return (
        1 if (is_nvidia and is_discrete) else 0,
        1 if is_discrete else 0,
        1 if is_nvidia else 0,
        cu,
        mem if is_discrete else min(mem, 4 * 1024**3),
    )


def _device_supports_fp64(device: Any) -> bool:
    dbl_cfg = int(getattr(device, "double_fp_config", 0) or 0)
    if dbl_cfg != 0:
        return True
    exts = str(getattr(device, "extensions", "") or "")
    return "cl_khr_fp64" in exts or "cl_amd_fp64" in exts


def select_opencl_device(
    *,
    require_fp64: bool = False,
    platforms: list[Any] | None = None,
    raise_on_error: bool = False,
) -> tuple[int, int, GPUBackendInfo] | None:
    """Select the highest-ranked OpenCL GPU, preferring discrete NVIDIA RTX."""
    if platforms is None:
        try:
            import pyopencl as cl
        except ImportError as exc:
            if raise_on_error:
                raise RuntimeError(f"Explicit OpenCL backend requested, but pyopencl import failed: {exc}") from exc
            return None
        try:
            platforms = list(cl.get_platforms())
            gpu_type = cl.device_type.GPU
        except Exception as exc:
            if raise_on_error:
                raise RuntimeError(f"Explicit OpenCL backend requested, but OpenCL platform query failed: {exc}") from exc
            if isinstance(exc, (cl.Error, RuntimeError, OSError)):
                return None
            raise
    else:
        gpu_type = None

    candidates: list[tuple[tuple[int, int, int, int, int], int, int, GPUBackendInfo]] = []
    for p_idx, plat in enumerate(platforms):
        try:
            devs = plat.get_devices(device_type=gpu_type) if gpu_type is not None else plat.get_devices()
        except Exception:
            continue
        all_devs = None
        if gpu_type is not None:
            try:
                all_devs = plat.get_devices()
            except Exception:
                all_devs = None
        for d_idx, dev in enumerate(devs):
            fp64 = _device_supports_fp64(dev)
            if require_fp64 and not fp64:
                continue
            plat_dev_idx = d_idx
            if all_devs is not None:
                for idx_all, candidate_dev in enumerate(all_devs):
                    if candidate_dev == dev:
                        plat_dev_idx = idx_all
                        break
            rank = score_opencl_device(plat, dev)
            mem = int(getattr(dev, "global_mem_size", 0) or 0)
            info = GPUBackendInfo(
                backend="opencl",
                device_name=str(getattr(dev, "name", "OpenCL GPU")).strip(),
                platform_name=str(getattr(plat, "name", "")).strip(),
                platform_index=p_idx,
                device_index=plat_dev_idx,
                vendor_id=int(getattr(dev, "vendor_id", 0) or 0),
                compute_units=int(getattr(dev, "max_compute_units", 0) or 0),
                vram_total_bytes=mem,
                vram_free_bytes=int(mem * 0.8),
                host_unified_memory=bool(getattr(dev, "host_unified_memory", False)),
                supports_fp64=fp64,
            )
            candidates.append((rank, -p_idx, -plat_dev_idx, info))
    if not candidates:
        return None
    candidates.sort(key=lambda item: (item[0], item[1], item[2]), reverse=True)
    best = candidates[0][3]
    assert best.platform_index is not None and best.device_index is not None
    return best.platform_index, best.device_index, best


def _probe_cupy(*, strict: bool = False) -> GPUBackendInfo | None:
    try:
        import cupy as cp
    except ImportError as exc:
        if strict:
            raise RuntimeError(f"Explicit CuPy/CUDA backend requested, but CuPy import failed: {exc}") from exc
        return None
    try:
        if cp.cuda.runtime.getDeviceCount() <= 0:
            if strict:
                raise RuntimeError("Explicit CuPy/CUDA backend requested, but no CUDA devices are available")
            return None
        dev_id = int(cp.cuda.runtime.getDevice())
        props = cp.cuda.runtime.getDeviceProperties(dev_id)
        raw_name = props.get("name", b"CUDA GPU")
        name = raw_name.decode("utf-8", errors="replace") if isinstance(raw_name, bytes) else str(raw_name)
        free_b, total_b = cp.cuda.runtime.memGetInfo()
        sm_count = int(props.get("multiProcessorCount", 0) or 0)
        return GPUBackendInfo(
            backend="cupy",
            device_name=name,
            platform_name="NVIDIA CUDA",
            platform_index=0,
            device_index=dev_id,
            vendor_id=0x10DE,
            compute_units=sm_count,
            vram_total_bytes=int(total_b),
            vram_free_bytes=int(free_b),
            host_unified_memory=bool(props.get("integrated", 0)),
            supports_fp64=True,
        )
    except Exception as exc:
        if strict:
            raise RuntimeError(f"Explicit CuPy/CUDA backend requested, but CUDA probe failed: {exc}") from exc
        if isinstance(exc, (RuntimeError, OSError)):
            return None
        raise


def get_gpu_backend(device: str | None = None, *, require_fp64: bool = True) -> GPUBackendInfo:
    """Return active GPU backend info ('cupy', 'opencl', or 'cpu')."""
    pref = resolve_device_preference(device)
    if pref == "cpu":
        return GPUBackendInfo(backend="cpu", device_name="CPU (NumPy float64)")
    if pref == "cupy":
        cupy_info = _probe_cupy(strict=True)
        assert cupy_info is not None
        return cupy_info
    if pref == "opencl":
        cl_sel = select_opencl_device(require_fp64=require_fp64, raise_on_error=True)
        if cl_sel is None:
            raise RuntimeError(
                "Explicit OpenCL backend requested, but no suitable OpenCL GPU device was found"
            )
        return cl_sel[2]
    cupy_info = _probe_cupy(strict=False)
    if cupy_info is not None:
        return cupy_info
    cl_sel = select_opencl_device(require_fp64=require_fp64, raise_on_error=False)
    if cl_sel is not None:
        return cl_sel[2]
    return GPUBackendInfo(backend="cpu", device_name="CPU fallback")


def estimate_vram_batch_size(
    bytes_per_item: int,
    *,
    device: str | None = None,
    vram_fraction: float = 0.65,
    min_batch: int = 16,
    max_batch: int = 65536,
) -> int:
    """Dynamically size GPU batches using free VRAM (~65% budget, safely capped)."""
    resolve_device_preference(device)
    item_b = max(1, int(bytes_per_item))
    info = get_gpu_backend(device, require_fp64=False)
    if info.backend == "cpu" or info.vram_free_bytes <= 0:
        budget = 512 * 1024 * 1024
    else:
        budget = int(min(info.vram_free_bytes, 16 * 1024**3) * float(vram_fraction))
    return max(int(min_batch), min(int(max_batch), budget // item_b))


def get_pyfai_method(device: str | None = None) -> tuple[Any, ...]:
    """Select pyFAI integration method: discrete OpenCL CSR when available, else Cython."""
    pref = resolve_device_preference(device)
    if pref == "cpu":
        return ("no", "histogram", "cython")
    cl_sel = select_opencl_device(require_fp64=False, raise_on_error=(pref == "opencl"))
    if cl_sel is not None:
        plat_idx, dev_idx, _info = cl_sel
        return ("no", "csr", "opencl", (plat_idx, dev_idx))
    if pref == "opencl":
        raise RuntimeError(
            "Explicit OpenCL backend requested for pyFAI, but no suitable OpenCL GPU device was found"
        )
    return ("no", "histogram", "cython")


# Cached OpenCL context, queue, compiled kernels & per-device lock keyed by (plat_idx, dev_idx)
_CL_CACHE: dict[tuple[int, int], tuple[Any, Any, dict[str, Any], threading.RLock]] = {}

_OPENCL_KERNELS_SRC = r"""
#pragma OPENCL EXTENSION cl_khr_fp64 : enable

inline int bsearch_right(
    __global const double* t,
    const int n,
    const double q
) {
    int lo = 0;
    int hi = n;
    while (lo < hi) {
        int mid = lo + ((hi - lo) >> 1);
        if (q < t[mid]) {
            hi = mid;
        } else {
            lo = mid + 1;
        }
    }
    return lo;
}

inline int bsearch_left(
    __global const double* t,
    const int n,
    const double q
) {
    int lo = 0;
    int hi = n;
    while (lo < hi) {
        int mid = lo + ((hi - lo) >> 1);
        if (t[mid] < q) {
            lo = mid + 1;
        } else {
            hi = mid;
        }
    }
    return lo;
}

__kernel void shape_xcorr_f64(
    __global const double* feat_t,
    __global const double* feat_y,
    const int n_feat,
    __global const double* load_t,
    __global const double* load_y,
    const int n_load,
    __global const double* shifts,
    const int n_shifts,
    const double gap,
    const int is_step,
    __global double* out_scores
) {
    const int s = get_global_id(0);
    if (s >= n_shifts) return;
    const double shift = shifts[s];
    const double t0 = load_t[0];
    const double t_last = load_t[n_load - 1];

    int count = 0;
    double sum_x = 0.0;
    double sum_y = 0.0;

    // Pass 1: mean over valid paired samples
    for (int j = 0; j < n_feat; ++j) {
        const double fx = feat_y[j];
        if (!isfinite(fx)) continue;
        const double q = feat_t[j] + shift;
        if (!(q >= t0 && q <= t_last)) continue;
        int idx = bsearch_right(load_t, n_load, q) - 1;
        if (idx < 0) continue;
        double ly = NAN;
        if (load_t[idx] == q) {
            if (isfinite(load_y[idx])) ly = load_y[idx];
        } else {
            if (idx + 1 < n_load && (load_t[idx + 1] - load_t[idx]) <= gap && isfinite(load_y[idx])) {
                if (is_step != 0) {
                    ly = load_y[idx];
                } else if (isfinite(load_y[idx + 1])) {
                    double w = (q - load_t[idx]) / (load_t[idx + 1] - load_t[idx]);
                    ly = (1.0 - w) * load_y[idx] + w * load_y[idx + 1];
                }
            }
        }
        if (isfinite(ly)) {
            count += 1;
            sum_x += fx;
            sum_y += ly;
        }
    }
    if (count < 8) {
        out_scores[s] = NAN;
        return;
    }
    const double mean_x = sum_x / (double)count;
    const double mean_y = sum_y / (double)count;
    double ss_x = 0.0;
    double ss_y = 0.0;
    double cov = 0.0;

    // Pass 2: centered dot products
    for (int j = 0; j < n_feat; ++j) {
        const double fx = feat_y[j];
        if (!isfinite(fx)) continue;
        const double q = feat_t[j] + shift;
        if (!(q >= t0 && q <= t_last)) continue;
        int idx = bsearch_right(load_t, n_load, q) - 1;
        if (idx < 0) continue;
        double ly = NAN;
        if (load_t[idx] == q) {
            if (isfinite(load_y[idx])) ly = load_y[idx];
        } else {
            if (idx + 1 < n_load && (load_t[idx + 1] - load_t[idx]) <= gap && isfinite(load_y[idx])) {
                if (is_step != 0) {
                    ly = load_y[idx];
                } else if (isfinite(load_y[idx + 1])) {
                    double w = (q - load_t[idx]) / (load_t[idx + 1] - load_t[idx]);
                    ly = (1.0 - w) * load_y[idx] + w * load_y[idx + 1];
                }
            }
        }
        if (isfinite(ly)) {
            double dx = fx - mean_x;
            double dy = ly - mean_y;
            ss_x += dx * dx;
            ss_y += dy * dy;
            cov += dx * dy;
        }
    }
    double den = sqrt(ss_x) * sqrt(ss_y);
    if (!(den > 0.0) || !isfinite(den)) {
        out_scores[s] = NAN;
    } else {
        out_scores[s] = cov / den;
    }
}

__kernel void elastic_deriv_xcorr_f64(
    __global const double* t_e,
    __global const double* de,
    const int n_el,
    __global const double* t_force,
    __global const double* force,
    const int n_force,
    __global const double* dt_grid,
    const int n_grid,
    const int min_points,
    __global double* out_scores,
    __global int* out_n_used
) {
    const int g = get_global_id(0);
    if (g >= n_grid) return;
    const double dt = dt_grid[g];
    const double tf0 = t_force[0];
    const double tf_last = t_force[n_force - 1];

    int count = 0;
    double sum_x = 0.0;
    double sum_y = 0.0;

    // Helper: sample f_hat at j and j+1
    double prev_f = NAN;
    int prev_ok = 0;
    for (int j = 0; j < n_el; ++j) {
        double q = t_e[j] + dt;
        int cur_ok = 0;
        double cur_f = NAN;
        if (q >= tf0 && q <= tf_last) {
            if (n_force == 1) {
                cur_f = force[0];
            } else {
                int idx = bsearch_right(t_force, n_force, q) - 1;
                if (idx < 0) idx = 0;
                if (idx > n_force - 2) idx = n_force - 2;
                double denom = t_force[idx + 1] - t_force[idx];
                if (denom == 0.0) {
                    cur_f = force[idx];
                } else {
                    double w = (q - t_force[idx]) / denom;
                    cur_f = force[idx] + w * (force[idx + 1] - force[idx]);
                }
            }
            if (isfinite(cur_f)) cur_ok = 1;
        }
        if (j > 0 && prev_ok && cur_ok) {
            double df = cur_f - prev_f;
            double dx = de[j - 1];
            if (isfinite(dx) && isfinite(df)) {
                count += 1;
                sum_x += dx;
                sum_y += df;
            }
        }
        prev_f = cur_f;
        prev_ok = cur_ok;
    }
    out_n_used[g] = count;
    if (count < min_points || count < 2) {
        out_scores[g] = 0.0;
        return;
    }
    const double mx = sum_x / (double)count;
    const double my = sum_y / (double)count;
    double ss_x = 0.0;
    double ss_y = 0.0;
    double cov = 0.0;

    prev_f = NAN;
    prev_ok = 0;
    for (int j = 0; j < n_el; ++j) {
        double q = t_e[j] + dt;
        int cur_ok = 0;
        double cur_f = NAN;
        if (q >= tf0 && q <= tf_last) {
            if (n_force == 1) {
                cur_f = force[0];
            } else {
                int idx = bsearch_right(t_force, n_force, q) - 1;
                if (idx < 0) idx = 0;
                if (idx > n_force - 2) idx = n_force - 2;
                double denom = t_force[idx + 1] - t_force[idx];
                if (denom == 0.0) {
                    cur_f = force[idx];
                } else {
                    double w = (q - t_force[idx]) / denom;
                    cur_f = force[idx] + w * (force[idx + 1] - force[idx]);
                }
            }
            if (isfinite(cur_f)) cur_ok = 1;
        }
        if (j > 0 && prev_ok && cur_ok) {
            double df = cur_f - prev_f;
            double dx = de[j - 1];
            if (isfinite(dx) && isfinite(df)) {
                double cx = dx - mx;
                double cy = df - my;
                ss_x += cx * cx;
                ss_y += cy * cy;
                cov += cx * cy;
            }
        }
        prev_f = cur_f;
        prev_ok = cur_ok;
    }
    double den = sqrt(ss_x) * sqrt(ss_y);
    out_scores[g] = (den > 0.0 && isfinite(den)) ? (cov / den) : 0.0;
}

__kernel void exposure_stats_f64(
    __global const double* t,
    __global const double* y,
    const int n_t,
    __global const double* starts,
    __global const double* ends,
    const int n_exp,
    const double gap,
    const int is_step,
    __global double* out_area,
    __global double* out_covered,
    __global double* out_min,
    __global double* out_max,
    __global int* out_ov_start,
    __global int* out_ov_end,
    __global int* out_has_extrema,
    __global int* out_first_gap,
    __global int* out_first_nonfinite
) {
    const int k = get_global_id(0);
    if (k >= n_exp) return;
    const double a = starts[k];
    const double b = ends[k];
    if (!(b > a)) {
        out_area[k] = 0.0;
        out_covered[k] = 0.0;
        out_min[k] = NAN;
        out_max[k] = NAN;
        out_ov_start[k] = -1;
        out_ov_end[k] = -1;
        out_has_extrema[k] = 0;
        out_first_gap[k] = -1;
        out_first_nonfinite[k] = -1;
        return;
    }
    int first = bsearch_right(t, n_t, a) - 1;
    if (first < 0) first = 0;
    int last = bsearch_left(t, n_t, b);
    if (last > n_t - 1) last = n_t - 1;

    double area = 0.0;
    double covered = 0.0;
    double vmin = INFINITY;
    double vmax = -INFINITY;
    int ov_start = -1;
    int ov_end = -1;
    int has_ext = 0;
    int first_gap = -1;
    int first_nf = -1;

    for (int i = first; i < last; ++i) {
        double lo = (a > t[i]) ? a : t[i];
        double hi = (b < t[i + 1]) ? b : t[i + 1];
        if (hi <= lo) continue;
        if (ov_start < 0) ov_start = i;
        ov_end = i + 1;
        if ((t[i + 1] - t[i]) > gap) {
            if (first_gap < 0) first_gap = i;
            continue;
        }
        if (!isfinite(y[i]) || (is_step == 0 && !isfinite(y[i + 1]))) {
            if (first_nf < 0) first_nf = i;
            continue;
        }
        double v0, v1;
        if (is_step != 0) {
            v0 = y[i];
            v1 = y[i];
        } else {
            double slope = (y[i + 1] - y[i]) / (t[i + 1] - t[i]);
            v0 = y[i] + slope * (lo - t[i]);
            v1 = y[i] + slope * (hi - t[i]);
        }
        covered += (hi - lo);
        area += (hi - lo) * (v0 + v1) * 0.5;
        if (v0 < vmin) vmin = v0;
        if (v1 < vmin) vmin = v1;
        if (v0 > vmax) vmax = v0;
        if (v1 > vmax) vmax = v1;
        has_ext = 1;
    }
    out_area[k] = area;
    out_covered[k] = covered;
    out_min[k] = has_ext ? vmin : NAN;
    out_max[k] = has_ext ? vmax : NAN;
    out_ov_start[k] = ov_start;
    out_ov_end[k] = ov_end;
    out_has_extrema[k] = has_ext;
    out_first_gap[k] = first_gap;
    out_first_nonfinite[k] = first_nf;
}
"""

_CUDA_KERNELS_SRC = r"""
extern "C" {

__device__ __forceinline__ bool is_fin_f64(double v) {
    return (v == v) && ((v - v) == 0.0);
}

__device__ __forceinline__ int bsearch_right(const double* t, int n, double q) {
    int lo = 0;
    int hi = n;
    while (lo < hi) {
        int mid = lo + ((hi - lo) >> 1);
        if (q < t[mid]) hi = mid;
        else lo = mid + 1;
    }
    return lo;
}

__device__ __forceinline__ int bsearch_left(const double* t, int n, double q) {
    int lo = 0;
    int hi = n;
    while (lo < hi) {
        int mid = lo + ((hi - lo) >> 1);
        if (t[mid] < q) lo = mid + 1;
        else hi = mid;
    }
    return lo;
}

__global__ void exposure_stats_f64(
    const double* __restrict__ t,
    const double* __restrict__ y,
    const int n_t,
    const double* __restrict__ starts,
    const double* __restrict__ ends,
    const int n_exp,
    const double gap,
    const int is_step,
    double* __restrict__ out_area,
    double* __restrict__ out_covered,
    double* __restrict__ out_min,
    double* __restrict__ out_max,
    int* __restrict__ out_ov_start,
    int* __restrict__ out_ov_end,
    int* __restrict__ out_has_extrema,
    int* __restrict__ out_first_gap,
    int* __restrict__ out_first_nonfinite
) {
    const int k = blockIdx.x * blockDim.x + threadIdx.x;
    if (k >= n_exp) return;
    const double inf_v = __longlong_as_double(0x7ff0000000000000ULL);
    const double nan_v = __longlong_as_double(0x7ff8000000000000ULL);
    const double a = starts[k];
    const double b = ends[k];
    if (!(b > a)) {
        out_area[k] = 0.0;
        out_covered[k] = 0.0;
        out_min[k] = nan_v;
        out_max[k] = nan_v;
        out_ov_start[k] = -1;
        out_ov_end[k] = -1;
        out_has_extrema[k] = 0;
        out_first_gap[k] = -1;
        out_first_nonfinite[k] = -1;
        return;
    }
    int first = bsearch_right(t, n_t, a) - 1;
    if (first < 0) first = 0;
    int last = bsearch_left(t, n_t, b);
    if (last > n_t - 1) last = n_t - 1;

    double area = 0.0;
    double covered = 0.0;
    double vmin = inf_v;
    double vmax = -inf_v;
    int ov_start = -1;
    int ov_end = -1;
    int has_ext = 0;
    int first_gap = -1;
    int first_nf = -1;

    for (int i = first; i < last; ++i) {
        double lo = (a > t[i]) ? a : t[i];
        double hi = (b < t[i + 1]) ? b : t[i + 1];
        if (hi <= lo) continue;
        if (ov_start < 0) ov_start = i;
        ov_end = i + 1;
        if ((t[i + 1] - t[i]) > gap) {
            if (first_gap < 0) first_gap = i;
            continue;
        }
        if (!is_fin_f64(y[i]) || (is_step == 0 && !is_fin_f64(y[i + 1]))) {
            if (first_nf < 0) first_nf = i;
            continue;
        }
        double v0, v1;
        if (is_step != 0) {
            v0 = y[i];
            v1 = y[i];
        } else {
            double slope = (y[i + 1] - y[i]) / (t[i + 1] - t[i]);
            v0 = y[i] + slope * (lo - t[i]);
            v1 = y[i] + slope * (hi - t[i]);
        }
        covered += (hi - lo);
        area += (hi - lo) * (v0 + v1) * 0.5;
        if (v0 < vmin) vmin = v0;
        if (v1 < vmin) vmin = v1;
        if (v0 > vmax) vmax = v0;
        if (v1 > vmax) vmax = v1;
        has_ext = 1;
    }
    out_area[k] = area;
    out_covered[k] = covered;
    out_min[k] = has_ext ? vmin : nan_v;
    out_max[k] = has_ext ? vmax : nan_v;
    out_ov_start[k] = ov_start;
    out_ov_end[k] = ov_end;
    out_has_extrema[k] = has_ext;
    out_first_gap[k] = first_gap;
    out_first_nonfinite[k] = first_nf;
}

}
"""

_CUPY_MOD = None


def _get_opencl_runtime(plat_idx: int, dev_idx: int):
    key = (plat_idx, dev_idx)
    with _CL_CACHE_LOCK:
        cached = _CL_CACHE.get(key)
        if cached is not None:
            return cached
        import pyopencl as cl

        plat = cl.get_platforms()[plat_idx]
        all_devs = plat.get_devices()
        if 0 <= dev_idx < len(all_devs):
            dev = all_devs[dev_idx]
        else:
            dev = plat.get_devices(device_type=cl.device_type.GPU)[dev_idx]
        ctx = cl.Context([dev])
        queue = cl.CommandQueue(ctx)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            prg = cl.Program(ctx, _OPENCL_KERNELS_SRC).build()
            kernels = {
                "shape_xcorr_f64": cl.Kernel(prg, "shape_xcorr_f64"),
                "elastic_deriv_xcorr_f64": cl.Kernel(prg, "elastic_deriv_xcorr_f64"),
                "exposure_stats_f64": cl.Kernel(prg, "exposure_stats_f64"),
            }
        if len(_CL_CACHE) >= _CL_CACHE_MAX:
            _CL_CACHE.pop(next(iter(_CL_CACHE)))
        entry = (ctx, queue, kernels, threading.RLock())
        _CL_CACHE[key] = entry
        return entry


def _get_cupy_exposure_kernel():
    global _CUPY_MOD
    import cupy as cp

    with _CUPY_LOCK:
        if _CUPY_MOD is None:
            _CUPY_MOD = cp.RawModule(code=_CUDA_KERNELS_SRC)
        return _CUPY_MOD.get_function("exposure_stats_f64")


def _shape_xcorr_vectorized_xp(
    xp: Any,
    feat_t: np.ndarray,
    feat_y: np.ndarray,
    shifts: np.ndarray,
    load_t: np.ndarray,
    load_y: np.ndarray,
    gap: float,
    is_step: bool,
) -> np.ndarray:
    """Exact float64 batched shape correlation on NumPy or CuPy."""
    ft = xp.asarray(feat_t, dtype=xp.float64)
    fy = xp.asarray(feat_y, dtype=xp.float64)
    lt = xp.asarray(load_t, dtype=xp.float64)
    ly = xp.asarray(load_y, dtype=xp.float64)
    sh = xp.asarray(shifts, dtype=xp.float64)
    n_load = int(lt.shape[0])

    q = sh[:, None] + ft[None, :]  # (S, M)
    in_bounds = (q >= lt[0]) & (q <= lt[-1])
    idx = xp.searchsorted(lt, q, side="right") - 1
    idx_clamped = xp.clip(idx, 0, max(0, n_load - 1))
    idx_next = xp.clip(idx_clamped + 1, 0, max(0, n_load - 1))

    t_left = lt[idx_clamped]
    t_right = lt[idx_next]
    y_left = ly[idx_clamped]
    y_right = ly[idx_next]

    exact = in_bounds & (idx >= 0) & (t_left == q)
    has_bracket = in_bounds & (~exact) & (idx >= 0) & ((idx + 1) < n_load) & ((t_right - t_left) <= gap)

    sampled = xp.full(q.shape, xp.nan, dtype=xp.float64)
    exact_ok = exact & xp.isfinite(y_left)
    sampled = xp.where(exact_ok, y_left, sampled)

    if is_step:
        step_ok = has_bracket & xp.isfinite(y_left)
        sampled = xp.where(step_ok, y_left, sampled)
    else:
        interp_ok = has_bracket & xp.isfinite(y_left) & xp.isfinite(y_right)
        denom = xp.where(interp_ok, t_right - t_left, 1.0)
        w = (q - t_left) / denom
        interp_val = (1.0 - w) * y_left + w * y_right
        sampled = xp.where(interp_ok, interp_val, sampled)

    valid = xp.isfinite(fy)[None, :] & xp.isfinite(sampled)
    counts = xp.sum(valid, axis=1)
    safe_counts = xp.maximum(counts, 1)

    fx_valid = xp.where(valid, fy[None, :], 0.0)
    ly_valid = xp.where(valid, sampled, 0.0)
    mx = xp.sum(fx_valid, axis=1) / safe_counts
    my = xp.sum(ly_valid, axis=1) / safe_counts

    dx = xp.where(valid, fy[None, :] - mx[:, None], 0.0)
    dy = xp.where(valid, sampled - my[:, None], 0.0)
    ss_x = xp.sum(dx * dx, axis=1)
    ss_y = xp.sum(dy * dy, axis=1)
    cov = xp.sum(dx * dy, axis=1)

    den = xp.sqrt(ss_x) * xp.sqrt(ss_y)
    ok_r = (counts >= 8) & (den > 0.0) & xp.isfinite(den)
    denom_r = xp.where(ok_r, den, 1.0)
    scores = xp.where(ok_r, cov / denom_r, xp.nan)
    return cp_to_numpy(scores)


def cp_to_numpy(arr: Any) -> np.ndarray:
    if hasattr(arr, "get"):
        return np.asarray(arr.get())
    return np.asarray(arr)


def batched_shape_xcorr(
    feature_t,
    feature_values,
    t0: float,
    t1: float,
    shifts: np.ndarray,
    load_t: np.ndarray,
    load_y: np.ndarray,
    kind: str,
    gap: float,
    *,
    device: str | None = None,
) -> np.ndarray:
    """Evaluate Pearson shape correlation over a shift grid in float64 on GPU/CPU."""
    pref = resolve_device_preference(device)
    ft_all = _as_1d_f64(feature_t, "feature_t")
    fy_all = _as_1d_f64(feature_values, "feature_values")
    if ft_all.size != fy_all.size:
        raise ValueError(f"feature_t ({ft_all.size}) and feature_values ({fy_all.size}) lengths differ")
    sh_all = _as_1d_f64(shifts, "shifts")
    lt = _as_1d_f64(load_t, "load_t")
    ly = _as_1d_f64(load_y, "load_y")
    if lt.size != ly.size:
        raise ValueError(f"load_t ({lt.size}) and load_y ({ly.size}) lengths differ")
    is_step, gap_f = _validate_kind_and_gap(kind, gap)

    if sh_all.size == 0:
        return np.empty(0, dtype=np.float64)
    win_mask = (ft_all >= float(t0)) & (ft_all <= float(t1)) & np.isfinite(fy_all)
    ft = np.ascontiguousarray(ft_all[win_mask], dtype=np.float64)
    fy = np.ascontiguousarray(fy_all[win_mask], dtype=np.float64)
    if ft.size < 8 or lt.size == 0:
        return np.full(sh_all.size, np.nan, dtype=np.float64)

    info = get_gpu_backend(device, require_fp64=True)
    bytes_per_shift = max(64, ft.size * 64)
    chunk = estimate_vram_batch_size(bytes_per_shift, device=device, min_batch=32, max_batch=65536)

    if info.backend == "cupy":
        try:
            import cupy as cp

            out = np.empty(sh_all.size, dtype=np.float64)
            pos = 0
            cur_chunk = chunk
            while pos < sh_all.size:
                end = min(sh_all.size, pos + cur_chunk)
                try:
                    out[pos:end] = _shape_xcorr_vectorized_xp(
                        cp, ft, fy, sh_all[pos:end], lt, ly, gap_f, is_step
                    )
                    pos = end
                except cp.cuda.memory.OutOfMemoryError:
                    cp.get_default_memory_pool().free_all_blocks()
                    actual_chunk = end - pos
                    if actual_chunk <= 16:
                        raise
                    cur_chunk = max(16, actual_chunk // 2)
            return out
        except Exception as exc:
            if pref != "auto" or not _is_oom_error(exc):
                raise

    if info.backend == "opencl" and info.platform_index is not None and info.device_index is not None:
        try:
            import pyopencl as cl

            ctx, queue, kernels, cl_lock = _get_opencl_runtime(info.platform_index, info.device_index)
            mf = cl.mem_flags
            out = np.empty(sh_all.size, dtype=np.float64)
            with cl_lock:
                d_ft = cl.Buffer(ctx, mf.READ_ONLY | mf.COPY_HOST_PTR, hostbuf=ft)
                d_fy = cl.Buffer(ctx, mf.READ_ONLY | mf.COPY_HOST_PTR, hostbuf=fy)
                d_lt = cl.Buffer(ctx, mf.READ_ONLY | mf.COPY_HOST_PTR, hostbuf=lt)
                d_ly = cl.Buffer(ctx, mf.READ_ONLY | mf.COPY_HOST_PTR, hostbuf=ly)
                d_sh = cl.Buffer(ctx, mf.READ_ONLY | mf.COPY_HOST_PTR, hostbuf=sh_all)
                d_out = cl.Buffer(ctx, mf.WRITE_ONLY, out.nbytes)
                kernels["shape_xcorr_f64"](
                    queue,
                    (int(sh_all.size),),
                    None,
                    d_ft,
                    d_fy,
                    np.int32(ft.size),
                    d_lt,
                    d_ly,
                    np.int32(lt.size),
                    d_sh,
                    np.int32(sh_all.size),
                    np.float64(gap_f),
                    np.int32(1 if is_step else 0),
                    d_out,
                )
                cl.enqueue_copy(queue, out, d_out).wait()
            return out
        except Exception as exc:
            if pref != "auto" or not _is_oom_error(exc):
                raise

    # Vectorized float64 CPU fallback
    out = np.empty(sh_all.size, dtype=np.float64)
    for pos in range(0, sh_all.size, max(256, chunk)):
        end = min(sh_all.size, pos + max(256, chunk))
        out[pos:end] = _shape_xcorr_vectorized_xp(np, ft, fy, sh_all[pos:end], lt, ly, gap_f, is_step)
    return out


def _elastic_deriv_xcorr_xp(
    xp: Any,
    t_e: np.ndarray,
    de: np.ndarray,
    t_force: np.ndarray,
    force: np.ndarray,
    dt_grid: np.ndarray,
    min_points: int,
) -> tuple[np.ndarray, np.ndarray]:
    te = xp.asarray(t_e, dtype=xp.float64)
    dfe = xp.asarray(de, dtype=xp.float64)
    tf = xp.asarray(t_force, dtype=xp.float64)
    ff = xp.asarray(force, dtype=xp.float64)
    dts = xp.asarray(dt_grid, dtype=xp.float64)

    q = dts[:, None] + te[None, :]  # (G, N_el)
    before = q < tf[0]
    after = q > tf[-1]
    n_f = int(tf.shape[0])
    if n_f == 1:
        f_hat = xp.broadcast_to(ff[0], q.shape).copy()
    else:
        idx = xp.clip(xp.searchsorted(tf, q, side="right") - 1, 0, n_f - 2)
        t0 = tf[idx]
        t1 = tf[idx + 1]
        y0 = ff[idx]
        y1 = ff[idx + 1]
        denom = t1 - t0
        safe_denom = xp.where(denom == 0.0, 1.0, denom)
        w = xp.where(denom == 0.0, 0.0, (q - t0) / safe_denom)
        f_hat = y0 + w * (y1 - y0)

    f_hat = xp.where(after, ff[-1], f_hat)
    f_hat = xp.where(before, xp.nan, f_hat)

    mask = xp.isfinite(f_hat) & (~after)
    ok = mask[:, 1:] & mask[:, :-1] & xp.isfinite(dfe)[None, :]
    n_used = xp.sum(ok, axis=1).astype(xp.int32)

    df = f_hat[:, 1:] - f_hat[:, :-1]
    safe_n = xp.maximum(n_used.astype(xp.float64), 1.0)
    x_v = xp.where(ok, dfe[None, :], 0.0)
    y_v = xp.where(ok, df, 0.0)
    mx = xp.sum(x_v, axis=1) / safe_n
    my = xp.sum(y_v, axis=1) / safe_n
    dx = xp.where(ok, dfe[None, :] - mx[:, None], 0.0)
    dy = xp.where(ok, df - my[:, None], 0.0)
    den = xp.sqrt(xp.sum(dx * dx, axis=1)) * xp.sqrt(xp.sum(dy * dy, axis=1))
    valid_r = (n_used >= int(min_points)) & (n_used >= 2) & (den > 0.0) & xp.isfinite(den)
    safe_den = xp.where(valid_r, den, 1.0)
    scores = xp.where(valid_r, xp.sum(dx * dy, axis=1) / safe_den, 0.0)
    return cp_to_numpy(scores), cp_to_numpy(n_used)


def batched_elastic_xcorr_dt(
    t_e: np.ndarray,
    de: np.ndarray,
    t_force: np.ndarray,
    force: np.ndarray,
    dt_grid: np.ndarray,
    min_points: int = 8,
    *,
    device: str | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Evaluate strainlink derivative cross-correlation across dt_grid on GPU/CPU."""
    pref = resolve_device_preference(device)
    te = _as_1d_f64(t_e, "t_e")
    dfe = _as_1d_f64(de, "de")
    tf = _as_1d_f64(t_force, "t_force")
    ff = _as_1d_f64(force, "force")
    dts = _as_1d_f64(dt_grid, "dt_grid")
    if tf.size != ff.size:
        raise ValueError(f"t_force ({tf.size}) and force ({ff.size}) lengths differ")
    expected_de = max(0, te.size - 1)
    if dfe.size != expected_de:
        raise ValueError(f"de length ({dfe.size}) must equal max(0, len(t_e) - 1) ({expected_de})")
    min_pts = int(min_points)
    if min_pts < 0:
        raise ValueError(f"min_points must be nonnegative, got {min_points!r}")

    if dts.size == 0:
        return np.empty(0, dtype=np.float64), np.empty(0, dtype=np.int32)
    if te.size < 2 or tf.size == 0:
        return np.zeros(dts.size, dtype=np.float64), np.zeros(dts.size, dtype=np.int32)

    info = get_gpu_backend(device, require_fp64=True)
    bytes_per_grid = max(64, te.size * 64)
    chunk = estimate_vram_batch_size(bytes_per_grid, device=device, min_batch=32, max_batch=65536)

    if info.backend == "cupy":
        try:
            import cupy as cp

            scores = np.empty(dts.size, dtype=np.float64)
            n_used = np.empty(dts.size, dtype=np.int32)
            pos = 0
            cur_chunk = chunk
            while pos < dts.size:
                end = min(dts.size, pos + cur_chunk)
                try:
                    s_c, n_c = _elastic_deriv_xcorr_xp(cp, te, dfe, tf, ff, dts[pos:end], min_pts)
                    scores[pos:end] = s_c
                    n_used[pos:end] = n_c
                    pos = end
                except cp.cuda.memory.OutOfMemoryError:
                    cp.get_default_memory_pool().free_all_blocks()
                    actual_chunk = end - pos
                    if actual_chunk <= 16:
                        raise
                    cur_chunk = max(16, actual_chunk // 2)
            return scores, n_used
        except Exception as exc:
            if pref != "auto" or not _is_oom_error(exc):
                raise

    if info.backend == "opencl" and info.platform_index is not None and info.device_index is not None:
        try:
            import pyopencl as cl

            ctx, queue, kernels, cl_lock = _get_opencl_runtime(info.platform_index, info.device_index)
            mf = cl.mem_flags
            scores = np.empty(dts.size, dtype=np.float64)
            n_used = np.empty(dts.size, dtype=np.int32)
            with cl_lock:
                d_te = cl.Buffer(ctx, mf.READ_ONLY | mf.COPY_HOST_PTR, hostbuf=te)
                d_de = cl.Buffer(ctx, mf.READ_ONLY | mf.COPY_HOST_PTR, hostbuf=dfe)
                d_tf = cl.Buffer(ctx, mf.READ_ONLY | mf.COPY_HOST_PTR, hostbuf=tf)
                d_ff = cl.Buffer(ctx, mf.READ_ONLY | mf.COPY_HOST_PTR, hostbuf=ff)
                d_dts = cl.Buffer(ctx, mf.READ_ONLY | mf.COPY_HOST_PTR, hostbuf=dts)
                d_scores = cl.Buffer(ctx, mf.WRITE_ONLY, scores.nbytes)
                d_nused = cl.Buffer(ctx, mf.WRITE_ONLY, n_used.nbytes)
                kernels["elastic_deriv_xcorr_f64"](
                    queue,
                    (int(dts.size),),
                    None,
                    d_te,
                    d_de,
                    np.int32(te.size),
                    d_tf,
                    d_ff,
                    np.int32(tf.size),
                    d_dts,
                    np.int32(dts.size),
                    np.int32(min_pts),
                    d_scores,
                    d_nused,
                )
                cl.enqueue_copy(queue, scores, d_scores)
                cl.enqueue_copy(queue, n_used, d_nused).wait()
            return scores, n_used
        except Exception as exc:
            if pref != "auto" or not _is_oom_error(exc):
                raise

    scores = np.empty(dts.size, dtype=np.float64)
    n_used = np.empty(dts.size, dtype=np.int32)
    for pos in range(0, dts.size, max(256, chunk)):
        end = min(dts.size, pos + max(256, chunk))
        s_c, n_c = _elastic_deriv_xcorr_xp(np, te, dfe, tf, ff, dts[pos:end], min_pts)
        scores[pos:end] = s_c
        n_used[pos:end] = n_c
    return scores, n_used


def batched_exposure_stats(
    t: np.ndarray,
    y: np.ndarray,
    starts: np.ndarray,
    ends: np.ndarray,
    kind: str,
    gap: float,
    *,
    device: str | None = None,
) -> dict[str, np.ndarray] | None:
    """Compute exact float64 exposure-interval statistics on GPU (CuPy or OpenCL)."""
    pref = resolve_device_preference(device)
    t_c = _as_1d_f64(t, "t")
    y_c = _as_1d_f64(y, "y")
    s_c = _as_1d_f64(starts, "starts")
    e_c = _as_1d_f64(ends, "ends")
    if t_c.size != y_c.size:
        raise ValueError(f"t ({t_c.size}) and y ({y_c.size}) lengths differ")
    if s_c.size != e_c.size:
        raise ValueError(f"starts ({s_c.size}) and ends ({e_c.size}) lengths differ")
    is_step_b, gap_f = _validate_kind_and_gap(kind, gap)

    n_exp = int(s_c.size)
    if n_exp == 0 or t_c.size < 2:
        return None
    info = get_gpu_backend(device, require_fp64=True)
    if info.backend == "cpu":
        return None
    is_step = 1 if is_step_b else 0

    if info.backend == "cupy":
        try:
            import cupy as cp

            kern = _get_cupy_exposure_kernel()
            d_t = cp.asarray(t_c)
            d_y = cp.asarray(y_c)
            chunk = estimate_vram_batch_size(128, device=device, min_batch=256, max_batch=262144)

            out_area = np.empty(n_exp, dtype=np.float64)
            out_cov = np.empty(n_exp, dtype=np.float64)
            out_min = np.empty(n_exp, dtype=np.float64)
            out_max = np.empty(n_exp, dtype=np.float64)
            out_ovs = np.empty(n_exp, dtype=np.int32)
            out_ove = np.empty(n_exp, dtype=np.int32)
            out_ext = np.empty(n_exp, dtype=np.int32)
            out_fgap = np.empty(n_exp, dtype=np.int32)
            out_fnf = np.empty(n_exp, dtype=np.int32)

            pos = 0
            cur_chunk = chunk
            while pos < n_exp:
                end = min(n_exp, pos + cur_chunk)
                m = end - pos
                try:
                    d_s = cp.asarray(s_c[pos:end])
                    d_e = cp.asarray(e_c[pos:end])
                    d_area = cp.empty(m, dtype=cp.float64)
                    d_cov = cp.empty(m, dtype=cp.float64)
                    d_min = cp.empty(m, dtype=cp.float64)
                    d_max = cp.empty(m, dtype=cp.float64)
                    d_ovs = cp.empty(m, dtype=cp.int32)
                    d_ove = cp.empty(m, dtype=cp.int32)
                    d_ext = cp.empty(m, dtype=cp.int32)
                    d_fgap = cp.empty(m, dtype=cp.int32)
                    d_fnf = cp.empty(m, dtype=cp.int32)
                    block = 256
                    grid = (m + block - 1) // block
                    kern(
                        (grid,),
                        (block,),
                        (
                            d_t,
                            d_y,
                            np.int32(t_c.size),
                            d_s,
                            d_e,
                            np.int32(m),
                            np.float64(gap_f),
                            np.int32(is_step),
                            d_area,
                            d_cov,
                            d_min,
                            d_max,
                            d_ovs,
                            d_ove,
                            d_ext,
                            d_fgap,
                            d_fnf,
                        ),
                    )
                    out_area[pos:end] = cp.asnumpy(d_area)
                    out_cov[pos:end] = cp.asnumpy(d_cov)
                    out_min[pos:end] = cp.asnumpy(d_min)
                    out_max[pos:end] = cp.asnumpy(d_max)
                    out_ovs[pos:end] = cp.asnumpy(d_ovs)
                    out_ove[pos:end] = cp.asnumpy(d_ove)
                    out_ext[pos:end] = cp.asnumpy(d_ext)
                    out_fgap[pos:end] = cp.asnumpy(d_fgap)
                    out_fnf[pos:end] = cp.asnumpy(d_fnf)
                    pos = end
                except cp.cuda.memory.OutOfMemoryError:
                    cp.get_default_memory_pool().free_all_blocks()
                    if m <= 64:
                        raise
                    cur_chunk = max(64, m // 2)
            return {
                "area": out_area,
                "covered": out_cov,
                "min": out_min,
                "max": out_max,
                "ov_start": out_ovs,
                "ov_end": out_ove,
                "has_extrema": out_ext,
                "first_gap": out_fgap,
                "first_nonfinite": out_fnf,
            }
        except Exception as exc:
            if pref != "auto" or not _is_oom_error(exc):
                raise

    if info.backend == "opencl" and info.platform_index is not None and info.device_index is not None:
        try:
            import pyopencl as cl

            ctx, queue, kernels, cl_lock = _get_opencl_runtime(info.platform_index, info.device_index)
            mf = cl.mem_flags
            out_area = np.empty(n_exp, dtype=np.float64)
            out_cov = np.empty(n_exp, dtype=np.float64)
            out_min = np.empty(n_exp, dtype=np.float64)
            out_max = np.empty(n_exp, dtype=np.float64)
            out_ovs = np.empty(n_exp, dtype=np.int32)
            out_ove = np.empty(n_exp, dtype=np.int32)
            out_ext = np.empty(n_exp, dtype=np.int32)
            out_fgap = np.empty(n_exp, dtype=np.int32)
            out_fnf = np.empty(n_exp, dtype=np.int32)

            with cl_lock:
                d_t = cl.Buffer(ctx, mf.READ_ONLY | mf.COPY_HOST_PTR, hostbuf=t_c)
                d_y = cl.Buffer(ctx, mf.READ_ONLY | mf.COPY_HOST_PTR, hostbuf=y_c)
                d_s = cl.Buffer(ctx, mf.READ_ONLY | mf.COPY_HOST_PTR, hostbuf=s_c)
                d_e = cl.Buffer(ctx, mf.READ_ONLY | mf.COPY_HOST_PTR, hostbuf=e_c)
                d_area = cl.Buffer(ctx, mf.WRITE_ONLY, out_area.nbytes)
                d_cov = cl.Buffer(ctx, mf.WRITE_ONLY, out_cov.nbytes)
                d_min = cl.Buffer(ctx, mf.WRITE_ONLY, out_min.nbytes)
                d_max = cl.Buffer(ctx, mf.WRITE_ONLY, out_max.nbytes)
                d_ovs = cl.Buffer(ctx, mf.WRITE_ONLY, out_ovs.nbytes)
                d_ove = cl.Buffer(ctx, mf.WRITE_ONLY, out_ove.nbytes)
                d_ext = cl.Buffer(ctx, mf.WRITE_ONLY, out_ext.nbytes)
                d_fgap = cl.Buffer(ctx, mf.WRITE_ONLY, out_fgap.nbytes)
                d_fnf = cl.Buffer(ctx, mf.WRITE_ONLY, out_fnf.nbytes)

                kernels["exposure_stats_f64"](
                    queue,
                    (n_exp,),
                    None,
                    d_t,
                    d_y,
                    np.int32(t_c.size),
                    d_s,
                    d_e,
                    np.int32(n_exp),
                    np.float64(gap_f),
                    np.int32(is_step),
                    d_area,
                    d_cov,
                    d_min,
                    d_max,
                    d_ovs,
                    d_ove,
                    d_ext,
                    d_fgap,
                    d_fnf,
                )
                cl.enqueue_copy(queue, out_area, d_area)
                cl.enqueue_copy(queue, out_cov, d_cov)
                cl.enqueue_copy(queue, out_min, d_min)
                cl.enqueue_copy(queue, out_max, d_max)
                cl.enqueue_copy(queue, out_ovs, d_ovs)
                cl.enqueue_copy(queue, out_ove, d_ove)
                cl.enqueue_copy(queue, out_ext, d_ext)
                cl.enqueue_copy(queue, out_fgap, d_fgap)
                cl.enqueue_copy(queue, out_fnf, d_fnf).wait()
            return {
                "area": out_area,
                "covered": out_cov,
                "min": out_min,
                "max": out_max,
                "ov_start": out_ovs,
                "ov_end": out_ove,
                "has_extrema": out_ext,
                "first_gap": out_fgap,
                "first_nonfinite": out_fnf,
            }
        except Exception as exc:
            if pref != "auto" or not _is_oom_error(exc):
                raise
    return None


def _eval_pvoigt_res_jac_cp(
    cp: Any,
    par: Any,
    gx: Any,
    gy: Any,
    dx_rel: Any,
    ln2_4: float,
) -> tuple[Any, Any]:
    """Evaluate batched pseudo-Voigt residuals and Jacobian on CuPy without loop closures."""
    h = par[:, 0:1]
    c = par[:, 1:2]
    w = par[:, 2:3]
    eta = par[:, 3:4]
    ic = par[:, 4:5]
    gr = par[:, 5:6]
    z = (gx - c) / w
    z2 = z * z
    lor = 1.0 / (1.0 + 4.0 * z2)
    gau = cp.exp(-ln2_4 * z2)
    prof = eta * lor + (1.0 - eta) * gau
    mod = h * prof + ic + gr * dx_rel
    res = mod - gy
    dprof_dz = eta * (-8.0 * z * lor * lor) + (1.0 - eta) * (-2.0 * ln2_4 * z * gau)
    jac = cp.empty((int(gx.shape[0]), int(gx.shape[1]), 6), dtype=cp.float64)
    jac[:, :, 0] = prof
    jac[:, :, 1] = h * dprof_dz * (-1.0 / w)
    jac[:, :, 2] = h * dprof_dz * (-z / w)
    jac[:, :, 3] = h * (lor - gau)
    jac[:, :, 4] = 1.0
    jac[:, :, 5] = dx_rel
    return res, jac


def fit_peaks_batch_gpu(
    spectra: list[tuple[np.ndarray, np.ndarray]],
    window: dict[str, Any],
    *,
    snr_min: float = 5.0,
    device: str | None = None,
) -> list[dict[str, Any] | None] | None:
    """Batched float64 Levenberg-Marquardt pseudo-Voigt peak fitting on GPU.

    Returns a list of fit dicts matching ``preview.fit_peak`` for cleanly
    converged uniform-grid frames, and ``None`` entries for any frame with
    anomalous peak count, active bounds, or non-uniform window length so the
    caller runs ``fit_peak`` as an exact fallback.
    """
    pref = resolve_device_preference(device)
    if not isinstance(window, dict) or "lower" not in window or "upper" not in window:
        raise ValueError("window must be a dict with 'lower' and 'upper' bounds")
    if isinstance(window["lower"], (bool, np.bool_)) or isinstance(window["upper"], (bool, np.bool_)):
        raise ValueError("window bounds must be numeric, not boolean")
    lower_w = float(window["lower"])
    upper_w = float(window["upper"])
    if not np.isfinite(lower_w) or not np.isfinite(upper_w) or lower_w >= upper_w:
        raise ValueError("window bounds must be finite with lower < upper")
    if isinstance(snr_min, (bool, np.bool_)):
        raise ValueError("snr_min must be numeric, not boolean")
    snr_min_f = float(snr_min)
    if not np.isfinite(snr_min_f) or snr_min_f <= 0.0:
        raise ValueError("snr_min must be a positive finite number")

    n_spec = len(spectra)
    if n_spec < 8:
        if pref in {"cupy", "opencl"}:
            get_gpu_backend(device, require_fp64=True)
        return None
    info = get_gpu_backend(device, require_fp64=True)
    if info.backend != "cupy":
        return None

    xs: list[np.ndarray] = []
    ys: list[np.ndarray] = []
    for axis, intensity in spectra:
        x = _as_1d_f64(axis, "axis")
        y = _as_1d_f64(intensity, "intensity")
        if x.size != y.size:
            raise ValueError(f"axis ({x.size}) and intensity ({y.size}) lengths differ")
        keep = np.isfinite(x) & np.isfinite(y) & (x >= lower_w) & (x <= upper_w)
        xw, yw = x[keep], y[keep]
        if xw.size < 12:
            return None
        order = np.argsort(xw)
        xw, yw = xw[order], yw[order]
        if np.any(np.diff(xw) <= 0):
            return None
        xs.append(xw)
        ys.append(yw)

    lengths = {arr.size for arr in xs}
    if len(lengths) != 1:
        return None
    m_pts = next(iter(lengths))

    try:
        import cupy as cp
        from scipy.ndimage import gaussian_filter1d
        from scipy.signal import find_peaks, peak_widths

        # Prepare initial guesses & noise per spectrum (fast 1D C-level ops)
        x_mat = np.stack(xs, axis=0)  # (N, M)
        y_mat = np.stack(ys, axis=0)  # (N, M)
        p0 = np.zeros((n_spec, 6), dtype=np.float64)
        noises = np.zeros(n_spec, dtype=np.float64)
        refs = np.mean(x_mat, axis=1)
        spacings = np.median(np.diff(x_mat, axis=1), axis=1)
        spans = x_mat[:, -1] - x_mat[:, 0]
        eligible = np.zeros(n_spec, dtype=bool)
        edge_n = max(2, m_pts // 10)
        edge_idx = np.r_[np.arange(edge_n), np.arange(m_pts - edge_n, m_pts)]

        for i in range(n_spec):
            xi = x_mat[i]
            yi = y_mat[i]
            delta2 = np.diff(yi, n=2)
            med2 = np.median(delta2)
            noise = max(
                float(np.median(np.abs(delta2 - med2)) / (0.67448975 * np.sqrt(6.0))),
                float(np.ptp(yi)) * 1e-9,
                np.finfo(float).eps,
            )
            noises[i] = noise
            smooth = gaussian_filter1d(yi, 1)
            xe = xi[edge_idx] - refs[i]
            slope0, bg0 = np.polyfit(xe, smooth[edge_idx], 1)
            corrected = smooth - (bg0 + slope0 * (xi - refs[i]))
            peaks, _props = find_peaks(corrected, prominence=snr_min_f * noise, distance=3)
            if len(peaks) != 1:
                continue
            idx0 = int(peaks[0])
            slope, bg = np.polyfit(xe, yi[edge_idx], 1)
            amp = max(float(yi[idx0] - bg - slope * (xi[idx0] - refs[i])), noise)
            w0 = float(peak_widths(smooth, peaks, rel_height=0.5)[0][0] * spacings[i])
            w0 = float(np.clip(w0, spacings[i] * 2.0, spans[i] * 0.5))
            p0[i] = [amp, xi[idx0], w0, 0.5, bg, slope]
            eligible[i] = True

        cand_indices = np.flatnonzero(eligible)
        if cand_indices.size < 4:
            return None

        batch_sz = estimate_vram_batch_size(m_pts * 64 * 10, device=device, min_batch=16, max_batch=4096)
        results: list[dict[str, Any] | None] = [None] * n_spec
        ln2_4 = 4.0 * np.log(2.0)

        for start in range(0, cand_indices.size, batch_sz):
            sel = cand_indices[start : start + batch_sz]
            b_len = int(sel.size)
            gx = cp.asarray(x_mat[sel], dtype=cp.float64)  # (B, M)
            gy = cp.asarray(y_mat[sel], dtype=cp.float64)  # (B, M)
            gref = cp.asarray(refs[sel], dtype=cp.float64)[:, None]  # (B, 1)
            gp = cp.asarray(p0[sel], dtype=cp.float64)  # (B, 6)
            glow = cp.stack(
                [
                    cp.zeros(b_len, dtype=cp.float64),
                    gx[:, 0],
                    cp.asarray(spacings[sel], dtype=cp.float64),
                    cp.zeros(b_len, dtype=cp.float64),
                    cp.full(b_len, -cp.inf, dtype=cp.float64),
                    cp.full(b_len, -cp.inf, dtype=cp.float64),
                ],
                axis=1,
            )
            gupp = cp.stack(
                [
                    cp.full(b_len, cp.inf, dtype=cp.float64),
                    gx[:, -1],
                    cp.asarray(spans[sel] * 0.75, dtype=cp.float64),
                    cp.ones(b_len, dtype=cp.float64),
                    cp.full(b_len, cp.inf, dtype=cp.float64),
                    cp.full(b_len, cp.inf, dtype=cp.float64),
                ],
                axis=1,
            )

            lam = cp.full(b_len, 1e-3, dtype=cp.float64)
            eye6 = cp.eye(6, dtype=cp.float64)[None, :, :]
            dx_rel = gx - gref

            res, jac = _eval_pvoigt_res_jac_cp(cp, gp, gx, gy, dx_rel, ln2_4)
            cost = 0.5 * cp.sum(res * res, axis=1)

            for _it in range(28):
                jtj = cp.einsum("bmi,bmj->bij", jac, jac)
                jtr = cp.einsum("bmi,bm->bi", jac, res)
                diag = cp.diagonal(jtj, axis1=1, axis2=2)
                scale_diag = cp.maximum(diag, 1e-12)
                lhs = jtj + lam[:, None, None] * (scale_diag[:, :, None] * eye6)
                try:
                    step = cp.linalg.solve(lhs, -jtr[:, :, None])[:, :, 0]
                except np.linalg.LinAlgError:
                    break
                cand_p = cp.clip(gp + step, glow, gupp)
                cand_res, cand_jac = _eval_pvoigt_res_jac_cp(cp, cand_p, gx, gy, dx_rel, ln2_4)
                cand_cost = 0.5 * cp.sum(cand_res * cand_res, axis=1)
                accept = cand_cost < cost
                gp = cp.where(accept[:, None], cand_p, gp)
                res = cp.where(accept[:, None], cand_res, res)
                jac = cp.where(accept[:, None, None], cand_jac, jac)
                cost = cp.where(accept, cand_cost, cost)
                lam = cp.where(accept, cp.maximum(lam * 0.3, 1e-11), cp.minimum(lam * 4.0, 1e8))
                if bool(cp.all(cp.linalg.norm(step, axis=1) <= 1e-10 * (1.0 + cp.linalg.norm(gp, axis=1)))):
                    break

            jtj = cp.einsum("bmi,bmj->bij", jac, jac)
            jtr = cp.einsum("bmi,bm->bi", jac, res)
            grad_inf = cp.max(cp.abs(jtr), axis=1)
            rss = cp.sum(res * res, axis=1)

            hp = cp.asnumpy(gp)
            hrss = cp.asnumpy(rss)
            hjtj = cp.asnumpy(jtj)
            hgrad = cp.asnumpy(grad_inf)

            for k_idx, orig_i in enumerate(sel):
                h_v, c_v, w_v, eta_v, _ic_v, _gr_v = hp[k_idx]
                xi = x_mat[orig_i]
                sp = spacings[orig_i]
                span = spans[orig_i]
                # Fall back to exact scipy least_squares if near box bounds or unconverged
                at_bound = (
                    h_v <= 1e-9
                    or eta_v <= 1e-6
                    or eta_v >= 1.0 - 1e-6
                    or c_v <= xi[0] + 1e-9
                    or c_v >= xi[-1] - 1e-9
                    or w_v <= sp * 1.02
                    or w_v >= span * 0.735
                )
                if at_bound or not np.isfinite(hgrad[k_idx]) or hgrad[k_idx] > 1e-4 * max(1.0, hrss[k_idx]):
                    continue
                rms = float(np.sqrt(hrss[k_idx] / m_pts))
                snr = float(h_v / max(noises[orig_i], rms))
                diagnostics = {
                    "center": float(c_v),
                    "rms": rms,
                    "snr": snr,
                    "fwhm": float(w_v),
                    "eta": float(eta_v),
                    "n_points": int(m_pts),
                }
                if snr < snr_min_f:
                    continue
                if c_v - xi[0] < max(sp * 2.0, w_v * 0.5) or xi[-1] - c_v < max(sp * 2.0, w_v * 0.5):
                    continue
                try:
                    if np.linalg.matrix_rank(hjtj[k_idx]) < 6:
                        continue
                    cov = np.linalg.inv(hjtj[k_idx]) * float(hrss[k_idx]) / float(m_pts - 6)
                    if not np.isfinite(cov[1, 1]) or cov[1, 1] < 0.0:
                        continue
                    sigma = float(np.sqrt(cov[1, 1]))
                except np.linalg.LinAlgError:
                    continue
                if not np.isfinite(sigma) or sigma > w_v * 0.25:
                    continue
                results[orig_i] = {**diagnostics, "center_sigma": sigma, "status": "valid", "reason": ""}
        return results
    except Exception as exc:
        if pref == "auto" and _is_oom_error(exc):
            try:
                import cupy as cp

                cp.get_default_memory_pool().free_all_blocks()
            except Exception:
                pass
            return None
        raise
