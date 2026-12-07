"""Unit tests for default-on discrete GPU acceleration and CPU fallback."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from contextlib import redirect_stdout
import importlib.util
import io
import json
import os
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from insitulink import cli, demo, workflow
from insitulink.gpu_backend import (
    GPUBackendInfo,
    _is_oom_error,
    active_device_override,
    batched_elastic_xcorr_dt,
    batched_exposure_stats,
    batched_shape_xcorr,
    device_context,
    estimate_vram_batch_size,
    fit_peaks_batch_gpu,
    get_gpu_backend,
    get_pyfai_method,
    resolve_device_preference,
    select_opencl_device,
)
from insitulink.numerics import elastic_xcorr_veto, sample_channel, sample_channel_arrays
from insitulink.preview import _images, extract_features
from strainlink import agent as strainlink_agent
from strainlink.time_align import elastic_xcorr_dt, resolve_event_dt


class DeviceSelectionTests(unittest.TestCase):
    def test_default_preference_is_auto_and_env_overrides_work(self):
        with patch.dict(os.environ, {}, clear=False):
            os.environ.pop("INSITULINK_DEVICE", None)
            os.environ.pop("STRAINLINK_DEVICE", None)
            os.environ.pop("SYNRAD_GPU", None)
            self.assertEqual(resolve_device_preference(), "auto")
        with patch.dict(os.environ, {"INSITULINK_DEVICE": "cpu"}):
            self.assertEqual(resolve_device_preference(), "cpu")
            self.assertEqual(get_gpu_backend().backend, "cpu")
            self.assertEqual(get_pyfai_method(), ("no", "histogram", "cython"))
        with patch.dict(os.environ, {"SYNRAD_GPU": "0"}):
            self.assertEqual(resolve_device_preference(), "cpu")
        with device_context("cpu"):
            self.assertEqual(resolve_device_preference(), "cpu")
            self.assertEqual(get_gpu_backend().backend, "cpu")

    def test_discrete_nvidia_ranked_above_bigger_shared_ram_igpu(self):
        amd_igpu = SimpleNamespace(
            name="gfx1036",
            vendor_id=0x1002,
            max_compute_units=1,
            global_mem_size=int(36.03 * 1024**3),
            host_unified_memory=True,
            double_fp_config=63,
            extensions="cl_khr_fp64",
        )
        rtx_gpu = SimpleNamespace(
            name="NVIDIA GeForce RTX 5060 Ti",
            vendor_id=0x10DE,
            max_compute_units=36,
            global_mem_size=int(15.90 * 1024**3),
            host_unified_memory=False,
            double_fp_config=63,
            extensions="cl_khr_fp64",
        )
        platforms = [
            SimpleNamespace(name="AMD Accelerated Parallel Processing", get_devices=lambda **_kw: [amd_igpu]),
            SimpleNamespace(name="NVIDIA CUDA", get_devices=lambda **_kw: [rtx_gpu]),
        ]
        selected = select_opencl_device(require_fp64=True, platforms=platforms)
        self.assertIsNotNone(selected)
        plat_idx, dev_idx, info = selected
        self.assertEqual((plat_idx, dev_idx), (1, 0))
        self.assertIn("RTX", info.device_name)
        self.assertFalse(info.host_unified_memory)

    def test_vram_batch_estimation_is_bounded(self):
        batch = estimate_vram_batch_size(4096, min_batch=16, max_batch=8192)
        self.assertGreaterEqual(batch, 16)
        self.assertLessEqual(batch, 8192)


class NumericalEquivalenceTests(unittest.TestCase):
    def test_shape_xcorr_and_elastic_veto_match_across_backends(self):
        rng = np.random.default_rng(2026)
        load_t = np.linspace(0.0, 200.0, 4001)
        load_y = np.where(load_t < 40.0, 0.0, 12.5 * (load_t - 40.0)) + rng.normal(0.0, 0.05, load_t.size)
        load_y[900:905] = np.nan  # interior nonfinite segment
        feat_t = np.linspace(5.0, 120.0, 116)
        true_dt = 6.0
        feat_y = np.interp(feat_t + true_dt, load_t, np.nan_to_num(load_y)) * 1e-4
        shifts = np.linspace(-10.0, 20.0, 301)

        s_cpu = batched_shape_xcorr(feat_t, feat_y, 20.0, 80.0, shifts, load_t, load_y, "continuous", 0.2, device="cpu")
        for backend in ("cupy", "opencl", "auto"):
            s_dev = batched_shape_xcorr(
                feat_t, feat_y, 20.0, 80.0, shifts, load_t, load_y, "continuous", 0.2, device=backend
            )
            self.assertEqual(np.isnan(s_cpu).tolist(), np.isnan(s_dev).tolist())
            finite = np.isfinite(s_cpu)
            np.testing.assert_allclose(s_dev[finite], s_cpu[finite], rtol=1e-12, atol=1e-12)

        rep_cpu = elastic_xcorr_veto(feat_t, feat_y, 34.0, load_t, load_y, 1.0, 0.25, device="cpu")
        rep_auto = elastic_xcorr_veto(feat_t, feat_y, 34.0, load_t, load_y, 1.0, 0.25, device="auto")
        self.assertEqual(rep_cpu["veto"], rep_auto["veto"])
        self.assertAlmostEqual(rep_cpu["peak_r"], rep_auto["peak_r"], places=12)
        self.assertAlmostEqual(rep_cpu["peak_shift_s"], rep_auto["peak_shift_s"], places=12)

    def test_strainlink_elastic_xcorr_and_unresolved_sentinel(self):
        t_force = np.linspace(0.0, 160.0, 3201)
        force = np.clip((t_force - 25.0) * 18.0, 0.0, 900.0) + 2.0 * np.sin(0.5 * np.maximum(0.0, t_force - 25.0))
        t_mid = np.linspace(0.0, 100.0, 201)
        eps = (np.clip((t_mid + 4.5 - 25.0) * 18.0, 0.0, 900.0) + 2.0 * np.sin(0.5 * np.maximum(0.0, t_mid + 4.5 - 25.0))) * 1e-5

        dt_cpu, r_cpu, ok_cpu = elastic_xcorr_dt(t_mid, eps, t_force, force, n_grid=1601, device="cpu")
        for backend in ("cupy", "opencl", "auto"):
            dt_g, r_g, ok_g = elastic_xcorr_dt(t_mid, eps, t_force, force, n_grid=1601, device=backend)
            self.assertEqual(ok_cpu, ok_g)
            self.assertAlmostEqual(dt_cpu, dt_g, places=12)
            self.assertAlmostEqual(r_cpu, r_g, places=12)

        # Verify legacy strainlink unresolved contract remains dt_s=0.0 with onset_unresolved=True
        unresolved = resolve_event_dt(t_mid, np.zeros_like(t_mid), t_force, 500, force=force)
        self.assertEqual(unresolved["dt_s"], 0.0)
        self.assertTrue(unresolved["onset_unresolved"])

    def test_exposure_stats_and_sample_channel_equivalence(self):
        rng = np.random.default_rng(77)
        t = np.cumsum(rng.uniform(0.005, 0.02, 5000))
        y = 100.0 + 3.5 * t + 4.0 * np.sin(0.7 * t)
        y[1200] = np.nan
        t[2500:] += 0.5  # create an interior gap at index 2499
        starts = np.linspace(0.5, float(t[-1]) - 1.5, 120)
        ends = starts + 0.35

        for kind in ("continuous", "step"):
            rows_cpu = sample_channel(t, y, starts, ends, offset_s=0.15, kind=kind, max_gap_s=0.1, device="cpu")
            for backend in ("cupy", "opencl", "auto"):
                rows_dev = sample_channel(t, y, starts, ends, offset_s=0.15, kind=kind, max_gap_s=0.1, device=backend)
                self.assertEqual(len(rows_cpu), len(rows_dev))
                for rc, rd in zip(rows_cpu, rows_dev, strict=True):
                    self.assertEqual(rc["valid"], rd["valid"])
                    self.assertEqual(rc["flags"], rd["flags"])
                    self.assertEqual(rc["provenance"], rd["provenance"])
                    for key in ("mid", "mean", "min", "max", "coverage"):
                        if rc[key] is None:
                            self.assertIsNone(rd[key])
                        else:
                            self.assertAlmostEqual(rc[key], rd[key], places=11)

            arr_auto = sample_channel_arrays(t, np.nan_to_num(y, nan=120.0), starts, ends, offset_s=0.15, kind=kind, max_gap_s=1.0, device="auto")
            arr_cpu = sample_channel_arrays(t, np.nan_to_num(y, nan=120.0), starts, ends, offset_s=0.15, kind=kind, max_gap_s=1.0, device="cpu")
            np.testing.assert_array_equal(arr_auto["valid"], arr_cpu["valid"])
            np.testing.assert_allclose(arr_auto["mean"], arr_cpu["mean"], rtol=1e-12, atol=1e-12)

    def test_batched_peak_fitting_matches_cpu_and_cli_no_gpu_exit_codes(self):
        rng = np.random.default_rng(99)
        x = np.linspace(1.85, 2.15, 601)
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            frames = []
            files = []
            for i in range(16):
                c = 2.0 + (0.0 if i < 8 else (i - 7) * 0.0004)
                z = (x - c) / 0.016
                prof = 120.0 * (0.4 / (1.0 + 4.0 * z * z) + 0.6 * np.exp(-4.0 * np.log(2.0) * z * z))
                y = 10.0 + 2.0 * (x - 2.0) + prof + rng.normal(0.0, 0.2, x.size)
                sp = base / f"spec_{i:02d}.csv"
                np.savetxt(sp, np.c_[x, y], delimiter=",")
                frames.append({"source_file": None, "dataset": None, "frame_index": i, "t_mid_s": 1.0 + i * 1.5})
                files.append({"frame_index": i, "path": sp.name})
            cfg = {
                "type": "spectra",
                "axis": "d_A",
                "files": files,
                "baseline_frames": list(range(8)),
                "windows": [{"id": "p1", "lower": 1.92, "upper": 2.08}],
            }
            res_gpu = extract_features(cfg, frames, base, base / "out_gpu", device="auto")
            res_cpu = extract_features(cfg, frames, base, base / "out_cpu", device="cpu")
            self.assertEqual(res_gpu["signals"][0]["valid"], res_cpu["signals"][0]["valid"])
            np.testing.assert_allclose(
                res_gpu["signals"][0]["values"],
                res_cpu["signals"][0]["values"],
                rtol=1e-5,
                atol=1e-6,
            )

            # Verify CLI exit codes: tensile -> 0, thermal -> 2 (unresolved dt_s=null)
            code_ok = cli.main(["demo", "--case", "tensile", "--no-gpu", "--output", str(base / "demo_t")])
            code_th = cli.main(["demo", "--case", "thermal", "--device", "auto", "--output", str(base / "demo_th")])
            self.assertEqual(code_ok, 0)
            self.assertEqual(code_th, 2)

    @unittest.skipUnless(
        all(importlib.util.find_spec(name) for name in ("pyFAI", "fabio", "h5py")),
        "optional image dependencies unavailable",
    )
    def test_pyfai_opencl_vs_cpu_image_integration_equivalence(self):
        import fabio
        from pyFAI.detectors import Detector
        from pyFAI.integrator.azimuthal import AzimuthalIntegrator

        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            det = Detector(pixel1=1e-4, pixel2=1e-4, max_shape=(256, 256))
            ai = AzimuthalIntegrator(dist=0.08, poni1=0.0128, poni2=0.0128, detector=det, wavelength=1e-10)
            ai.save(str(base / "geom.poni"))
            q = ai.array_from_unit(shape=(256, 256), unit="q_A^-1")
            mask = np.zeros((256, 256), dtype=np.uint8)
            mask[(q > 0.12) & (q < 0.16)] = 1
            fabio.edfimage.EdfImage(data=mask).write(str(base / "mask.edf"))
            frames = []
            for i in range(6):
                c = 0.45 + i * 0.001
                img = (15.0 + 350.0 * np.exp(-4.0 * np.log(2.0) * ((q - c) / 0.014) ** 2)).astype(np.float32)
                img[10, 10] = np.nan
                fpath = base / f"frame_{i:02d}.edf"
                fabio.edfimage.EdfImage(data=img).write(str(fpath))
                frames.append({"source_file": fpath.name, "dataset": None, "frame_index": 0, "t_mid_s": 1.0 + i * 2.0})
            cfg = {
                "type": "images",
                "geometry": "geom.poni",
                "mask": "mask.edf",
                "correct_solid_angle": False,
                "polarization_factor": None,
                "npt": 500,
                "windows": [{"id": "p1", "lower": 0.40, "upper": 0.50}],
                "baseline_frames": [{"source_file": "frame_00.edf", "frame_index": 0}],
            }
            out_gpu = extract_features(cfg, frames, base, base / "out_gpu", device="auto")
            out_cpu = extract_features(cfg, frames, base, base / "out_cpu", device="cpu")
            self.assertEqual(out_gpu["signals"][0]["valid"], [True] * 6)
            np.testing.assert_allclose(
                out_gpu["signals"][0]["values"],
                out_cpu["signals"][0]["values"],
                rtol=1e-4,
                atol=1e-5,
            )


class AdversarialEdgeCaseAndConcurrencyTests(unittest.TestCase):
    def test_empty_single_and_all_nan_inputs_across_backends(self):
        for backend in ("cpu", "cupy", "opencl", "auto"):
            # Empty shifts -> empty float64 output
            empty_s = batched_shape_xcorr([], [], 0.0, 10.0, [], [], [], "continuous", 1.0, device=backend)
            self.assertEqual(empty_s.shape, (0,))
            self.assertEqual(empty_s.dtype, np.float64)

            # Single-element and all-NaN arrays -> all NaN, no OpenCL crash
            one_s = batched_shape_xcorr([1.0], [2.0], 0.0, 5.0, [0.0], [1.0], [2.0], "continuous", 1.0, device=backend)
            self.assertEqual(one_s.shape, (1,))
            self.assertTrue(np.isnan(one_s[0]))

            t_f = np.linspace(0.0, 20.0, 25)
            nan_y = np.full(25, np.nan, dtype=np.float64)
            nan_sh = np.array([0.0, np.nan, 1.0], dtype=np.float64)
            res_nan = batched_shape_xcorr(t_f, np.sin(t_f), 0.0, 20.0, nan_sh, t_f, nan_y, "continuous", 2.0, device=backend)
            self.assertTrue(np.all(np.isnan(res_nan)))

            # Elastic xcorr empty/single/all-NaN
            sc_e, nu_e = batched_elastic_xcorr_dt([], [], [], [], [], device=backend)
            self.assertEqual(sc_e.shape, (0,))
            self.assertEqual(nu_e.shape, (0,))
            sc_1, nu_1 = batched_elastic_xcorr_dt([1.0], [], [1.0], [2.0], [0.0], device=backend)
            np.testing.assert_array_equal(sc_1, [0.0])
            np.testing.assert_array_equal(nu_1, [0])
            sc_n, nu_n = batched_elastic_xcorr_dt(t_f, np.diff(np.sin(t_f)), t_f, nan_y, [0.0, 1.0], device=backend)
            np.testing.assert_array_equal(sc_n, [0.0, 0.0])
            np.testing.assert_array_equal(nu_n, [0, 0])

            # Exposure stats empty / single sample / all-NaN
            self.assertIsNone(batched_exposure_stats([], [], [], [], "continuous", 1.0, device=backend))
            self.assertIsNone(batched_exposure_stats([0.0], [1.0], [0.0], [1.0], "continuous", 1.0, device=backend))
            st_nan = batched_exposure_stats(t_f, nan_y, [1.0, 2.0], [3.0, 4.0], "continuous", 2.0, device=backend)
            if st_nan is not None:
                np.testing.assert_array_equal(st_nan["has_extrema"], [0, 0])
                self.assertTrue(np.all(np.isnan(st_nan["min"])))

    def test_non_contiguous_readonly_integer_and_list_inputs(self):
        load_t = np.arange(0, 200, dtype=np.int32)
        load_y = (load_t * 3 + 5).astype(np.uint16)
        feat_t_base = np.linspace(100.0, 10.0, 91)  # descending so [::-1] is ascending with negative stride
        feat_t_view = feat_t_base[::-2]
        feat_y_view = (np.sin(feat_t_view * 0.2) + feat_t_view * 0.05).copy()
        feat_t_ro = feat_t_view.copy()
        feat_t_ro.flags.writeable = False
        feat_y_ro = feat_y_view.copy()
        feat_y_ro.flags.writeable = False
        shifts_view = np.linspace(10.0, -10.0, 41)[::-1]

        ref = batched_shape_xcorr(
            feat_t_ro, feat_y_ro, 10.0, 100.0, shifts_view, load_t.tolist(), load_y.tolist(), "continuous", 2.0, device="cpu"
        )
        for backend in ("cupy", "opencl", "auto"):
            got = batched_shape_xcorr(
                feat_t_ro, feat_y_ro, 10.0, 100.0, shifts_view, load_t, load_y, "continuous", 2.0, device=backend
            )
            np.testing.assert_allclose(got, ref, rtol=1e-12, atol=1e-12, equal_nan=True)

        # Read-only / non-contiguous exposure stats
        starts_ro = np.array([5.0, 10.0, 15.0, 20.0])[::2]
        ends_ro = np.array([7.0, 12.0, 17.0, 22.0])[::2]
        starts_ro.flags.writeable = False
        ends_ro.flags.writeable = False
        rows_cpu = sample_channel(load_t, load_y, starts_ro, ends_ro, device="cpu")
        rows_gpu = sample_channel(load_t, load_y, starts_ro, ends_ro, device="auto")
        for rc, rg in zip(rows_cpu, rows_gpu, strict=True):
            self.assertAlmostEqual(rc["mean"], rg["mean"], places=12)

    def test_validation_errors_not_swallowed_by_gpu_fallback(self):
        t = np.linspace(0.0, 10.0, 20)
        y = np.sin(t)
        for backend in ("cpu", "cupy", "opencl", "auto"):
            with self.assertRaises(ValueError):
                batched_shape_xcorr(t, y[:-1], 0.0, 10.0, [0.0], t, y, "continuous", 1.0, device=backend)
            with self.assertRaises(ValueError):
                batched_shape_xcorr(t, y, 0.0, 10.0, [0.0], t, y[:-1], "continuous", 1.0, device=backend)
            with self.assertRaises(ValueError):
                batched_shape_xcorr(t, y, 0.0, 10.0, [0.0], t, y, "invalid_kind", 1.0, device=backend)
            with self.assertRaises(ValueError):
                batched_shape_xcorr(t, y, 0.0, 10.0, [0.0], t, y, "continuous", -1.0, device=backend)
            with self.assertRaises(ValueError):
                batched_shape_xcorr(t.reshape(4, 5), y.reshape(4, 5), 0.0, 10.0, [0.0], t, y, "continuous", 1.0, device=backend)
            with self.assertRaises(ValueError):
                batched_elastic_xcorr_dt(t, y, t, y, [0.0], device=backend)  # de must have len(t)-1
            with self.assertRaises(ValueError):
                batched_elastic_xcorr_dt(t, np.diff(y), t, y[:-1], [0.0], device=backend)
            with self.assertRaises(ValueError):
                batched_exposure_stats(t, y[:-1], [1.0], [2.0], "continuous", 1.0, device=backend)
            with self.assertRaises(ValueError):
                batched_exposure_stats(t, y, [1.0, 2.0], [2.0], "continuous", 1.0, device=backend)
            with self.assertRaises(ValueError):
                batched_exposure_stats(t, y, [1.0], [2.0], "bogus", 1.0, device=backend)
            with self.assertRaises(ValueError):
                fit_peaks_batch_gpu([], {"lower": 2.0, "upper": 1.0}, device=backend)
            with self.assertRaises(ValueError):
                fit_peaks_batch_gpu([], {"lower": 1.0, "upper": 2.0}, snr_min=-1.0, device=backend)

    def test_opencl_rejects_cpu_only_platform_when_gpu_query_fails(self):
        cpu_only_dev = SimpleNamespace(
            name="AMD Ryzen 9 9950X3D CPU",
            vendor_id=0x1022,
            max_compute_units=32,
            global_mem_size=64 * 1024**3,
            host_unified_memory=True,
            double_fp_config=63,
            extensions="cl_khr_fp64",
        )

        class _CPUOnlyPlatform:
            name = "CPU OpenCL"

            def get_devices(self, device_type=None):
                if device_type is not None:
                    raise RuntimeError("DEVICE_NOT_FOUND")
                return [cpu_only_dev]

        fake_cl = SimpleNamespace(
            get_platforms=lambda: [_CPUOnlyPlatform()],
            device_type=SimpleNamespace(GPU=4),
        )
        with patch.dict("sys.modules", {"pyopencl": fake_cl}):
            self.assertIsNone(select_opencl_device(require_fp64=True))

    def test_concurrent_multithreaded_gpu_execution_thread_safe(self):
        rng = np.random.default_rng(31415)
        load_t = np.linspace(0.0, 120.0, 1201)
        load_y = np.where(load_t < 20.0, 0.0, 10.0 * (load_t - 20.0)) + rng.normal(0.0, 0.05, load_t.size)
        feat_t = np.linspace(5.0, 90.0, 86)
        feat_y = np.interp(feat_t + 3.0, load_t, load_y) * 1e-4
        shifts = np.linspace(-8.0, 12.0, 101)
        starts = np.linspace(5.0, 100.0, 40)
        ends = starts + 0.5
        de = np.diff(feat_y)

        ref_xcorr = batched_shape_xcorr(feat_t, feat_y, 10.0, 75.0, shifts, load_t, load_y, "continuous", 0.5, device="cpu")
        ref_el_s, ref_el_n = batched_elastic_xcorr_dt(feat_t, de, load_t, load_y, shifts, min_points=8, device="cpu")
        ref_rows = sample_channel(load_t, load_y, starts, ends, device="cpu")
        ref_means = np.array([r["mean"] for r in ref_rows], dtype=np.float64)

        for backend in ("opencl", "cupy", "auto"):
            def _worker(idx: int, b: str = backend):
                s = batched_shape_xcorr(feat_t, feat_y, 10.0, 75.0, shifts, load_t, load_y, "continuous", 0.5, device=b)
                el_s, el_n = batched_elastic_xcorr_dt(feat_t, de, load_t, load_y, shifts, min_points=8, device=b)
                rows = sample_channel(load_t, load_y, starts, ends, device=b)
                means = np.array([r["mean"] for r in rows], dtype=np.float64)
                return idx, s, el_s, el_n, means

            with ThreadPoolExecutor(max_workers=8) as pool:
                outputs = list(pool.map(_worker, range(16)))
            for _idx, s, el_s, el_n, means in outputs:
                np.testing.assert_allclose(s, ref_xcorr, rtol=1e-12, atol=1e-12, equal_nan=True)
                np.testing.assert_allclose(el_s, ref_el_s, rtol=1e-12, atol=1e-12)
                np.testing.assert_array_equal(el_n, ref_el_n)
                np.testing.assert_allclose(means, ref_means, rtol=1e-12, atol=1e-12)


class HardenedDeviceValidationAndPropagationTests(unittest.TestCase):
    def test_upfront_device_validation_across_apis_before_short_circuits(self):
        t = np.linspace(0.0, 10.0, 5)
        y = np.sin(t)
        for bad_str in ("", "   ", "tpu", "mps"):
            with self.assertRaises(ValueError):
                resolve_device_preference(bad_str)
            with self.assertRaises(ValueError):
                with device_context(bad_str):
                    pass
            with self.assertRaises(ValueError):
                get_gpu_backend(bad_str)
            with self.assertRaises(ValueError):
                get_pyfai_method(bad_str)
            with self.assertRaises(ValueError):
                batched_shape_xcorr([], [], 0.0, 1.0, [], [], [], "continuous", 1.0, device=bad_str)
            with self.assertRaises(ValueError):
                batched_elastic_xcorr_dt([], [], [], [], [], device=bad_str)
            with self.assertRaises(ValueError):
                batched_exposure_stats([], [], [], [], "continuous", 1.0, device=bad_str)
            with self.assertRaises(ValueError):
                fit_peaks_batch_gpu([], {"lower": 1.0, "upper": 2.0}, device=bad_str)
            with self.assertRaises(ValueError):
                sample_channel(t, y, [], [], device=bad_str)
            with self.assertRaises(ValueError):
                sample_channel_arrays(t, y, [], [], device=bad_str)
            with self.assertRaises(ValueError):
                elastic_xcorr_veto(t, y, 5.0, t, y, 0.0, -1.0, device=bad_str)
            with self.assertRaises(ValueError):
                elastic_xcorr_dt([], [], [], [], device=bad_str)
            with self.assertRaises(ValueError):
                extract_features({"type": "spectra", "axis": "d_A", "device": bad_str}, [], Path("."), Path("."))

        for bad_type in (123, True, ["gpu"], object()):
            with self.assertRaises(TypeError):
                resolve_device_preference(bad_type)  # type: ignore[arg-type]
            with self.assertRaises(TypeError):
                with device_context(bad_type):  # type: ignore[arg-type]
                    pass
            with self.assertRaises(TypeError):
                batched_shape_xcorr([], [], 0.0, 1.0, [], [], [], "continuous", 1.0, device=bad_type)  # type: ignore[arg-type]
            with self.assertRaises(TypeError):
                batched_elastic_xcorr_dt([], [], [], [], [], device=bad_type)  # type: ignore[arg-type]
            with self.assertRaises(TypeError):
                batched_exposure_stats([], [], [], [], "continuous", 1.0, device=bad_type)  # type: ignore[arg-type]
            with self.assertRaises(TypeError):
                fit_peaks_batch_gpu([], {"lower": 1.0, "upper": 2.0}, device=bad_type)  # type: ignore[arg-type]
            with self.assertRaises(TypeError):
                sample_channel(t, y, [], [], device=bad_type)  # type: ignore[arg-type]
            with self.assertRaises(TypeError):
                elastic_xcorr_veto(t, y, 5.0, t, y, 0.0, -1.0, device=bad_type)  # type: ignore[arg-type]
            with self.assertRaises(TypeError):
                elastic_xcorr_dt([], [], [], [], device=bad_type)  # type: ignore[arg-type]
            with self.assertRaises(TypeError):
                extract_features({}, [], Path("."), Path("."), device=bad_type)  # type: ignore[arg-type]

        # Invalid env var raises upfront in CLI, agent, and resolve_event_dt short-circuits
        with patch.dict(os.environ, {"INSITULINK_DEVICE": "bogus"}):
            with self.assertRaises(ValueError):
                resolve_device_preference()
            with self.assertRaises(ValueError):
                resolve_event_dt(t, y, t, 0, load_status="missing")
            with self.assertRaises(ValueError):
                strainlink_agent.main(["align", "--demo", "heps_id07_eiger"])
            with tempfile.TemporaryDirectory() as tmp, redirect_stdout(io.StringIO()):
                self.assertEqual(cli.main(["inspect", "--output", tmp]), 2)

        # Blank env var falls back cleanly to default "auto" (or next valid env var)
        with patch.dict(os.environ, {"INSITULINK_DEVICE": "   ", "STRAINLINK_DEVICE": "cpu", "SYNRAD_GPU": ""}):
            self.assertEqual(resolve_device_preference(), "cpu")

    def test_explicit_device_probe_failure_raises_instead_of_cpu_fallback(self):
        with patch("cupy.cuda.runtime.getDeviceCount", return_value=0):
            with self.assertRaises(RuntimeError):
                get_gpu_backend("cupy")
            with self.assertRaises(RuntimeError):
                get_gpu_backend("cuda")
            # Auto still falls back gracefully when CUDA has 0 devices
            with patch("insitulink.gpu_backend.select_opencl_device", return_value=None):
                self.assertEqual(get_gpu_backend("auto").backend, "cpu")

        with patch("cupy.cuda.runtime.getDeviceCount", side_effect=RuntimeError("CUDA error")):
            with self.assertRaises(RuntimeError):
                get_gpu_backend("cupy")
            with patch("insitulink.gpu_backend.select_opencl_device", return_value=None):
                self.assertEqual(get_gpu_backend("auto").backend, "cpu")

        with patch("insitulink.gpu_backend.select_opencl_device", return_value=None):
            with self.assertRaises(RuntimeError):
                get_gpu_backend("opencl")
            with self.assertRaises(RuntimeError):
                get_pyfai_method("opencl")
            self.assertEqual(get_pyfai_method("auto"), ("no", "histogram", "cython"))

    def test_non_oom_kernel_errors_propagate_while_auto_oom_falls_back(self):
        t = np.linspace(0.0, 40.0, 81)
        y = np.sin(0.2 * t)
        shifts = np.linspace(-2.0, 2.0, 11)
        de = np.diff(y)
        starts = np.linspace(1.0, 30.0, 10)
        ends = starts + 0.5
        ref = batched_shape_xcorr(t, y, 0.0, 40.0, shifts, t, y, "continuous", 1.0, device="cpu")

        # Non-OOM RuntimeError must propagate even in "auto" mode and never be swallowed
        with patch("insitulink.gpu_backend._shape_xcorr_vectorized_xp", side_effect=ZeroDivisionError("unexpected")):
            for mode in ("cupy", "auto"):
                with self.assertRaises(ZeroDivisionError):
                    batched_shape_xcorr(t, y, 0.0, 40.0, shifts, t, y, "continuous", 1.0, device=mode)

        with patch("insitulink.gpu_backend._elastic_deriv_xcorr_xp", side_effect=RuntimeError("kernel bug")):
            for mode in ("cupy", "auto"):
                with self.assertRaises(RuntimeError):
                    batched_elastic_xcorr_dt(t, de, t, y, shifts, min_points=4, device=mode)

        with patch("insitulink.gpu_backend._get_cupy_exposure_kernel", side_effect=RuntimeError("nvrtc bug")):
            for mode in ("cupy", "auto"):
                with self.assertRaises(RuntimeError):
                    batched_exposure_stats(t, y, starts, ends, "continuous", 1.0, device=mode)

        # OpenCL non-OOM error must propagate on explicit "opencl" and "auto"
        with patch("insitulink.gpu_backend._get_opencl_runtime", side_effect=RuntimeError("cl build bug")):
            with self.assertRaises(RuntimeError):
                batched_shape_xcorr(t, y, 0.0, 40.0, shifts, t, y, "continuous", 1.0, device="opencl")
            with patch("insitulink.gpu_backend._probe_cupy", return_value=None):
                with self.assertRaises(RuntimeError):
                    batched_shape_xcorr(t, y, 0.0, 40.0, shifts, t, y, "continuous", 1.0, device="auto")

        # OOM falls back to CPU in "auto" mode, but propagates when device="cupy" is explicit
        from insitulink import gpu_backend as gb

        orig_xcorr_xp = gb._shape_xcorr_vectorized_xp

        def _oom_on_gpu(xp, *args, **kwargs):
            if xp is not np:
                raise MemoryError("OOM")
            return orig_xcorr_xp(xp, *args, **kwargs)

        with patch("insitulink.gpu_backend._shape_xcorr_vectorized_xp", side_effect=_oom_on_gpu):
            with self.assertRaises(MemoryError):
                batched_shape_xcorr(t, y, 0.0, 40.0, shifts, t, y, "continuous", 1.0, device="cupy")
            got = batched_shape_xcorr(t, y, 0.0, 40.0, shifts, t, y, "continuous", 1.0, device="auto")
            np.testing.assert_allclose(got, ref, rtol=1e-12, atol=1e-12, equal_nan=True)

        with patch("insitulink.gpu_backend._get_cupy_exposure_kernel", side_effect=MemoryError("OOM")):
            with self.assertRaises(MemoryError):
                batched_exposure_stats(t, y, starts, ends, "continuous", 1.0, device="cupy")
            self.assertIsNone(batched_exposure_stats(t, y, starts, ends, "continuous", 1.0, device="auto"))

    def test_device_context_overrides_features_device_while_validating_config(self):
        rng = np.random.default_rng(123)
        x = np.linspace(1.85, 2.15, 201)
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            frames = []
            files = []
            for i in range(10):
                z = (x - 2.0) / 0.02
                y = 10.0 + 100.0 * np.exp(-4.0 * np.log(2.0) * z * z) + rng.normal(0.0, 0.1, x.size)
                sp = base / f"spec_{i:02d}.csv"
                np.savetxt(sp, np.c_[x, y], delimiter=",")
                frames.append({"source_file": None, "dataset": None, "frame_index": i, "t_mid_s": 1.0 + i})
                files.append({"frame_index": i, "path": sp.name})
            cfg = {
                "type": "spectra",
                "axis": "d_A",
                "device": "cupy",
                "files": files,
                "baseline_frames": [0, 1, 2],
                "windows": [{"id": "p1", "lower": 1.92, "upper": 2.08}],
            }
            # device_context("cpu") overrides features.device="cupy" without importing cupy
            with device_context("cpu"):
                self.assertEqual(active_device_override(), "cpu")
                with patch.dict(sys.modules, {"cupy": None}):
                    res = extract_features(cfg, frames, base, base / "out_cpu")
                self.assertTrue(all(res["signals"][0]["valid"]))
                # Explicit function argument still overrides device_context
                with patch.dict(sys.modules, {"cupy": None}):
                    with self.assertRaises(RuntimeError):
                        extract_features(cfg, frames, base, base / "out_explicit", device="cupy")
                # Invalid features.device is still validated upfront under device_context("cpu")
                with self.assertRaises(ValueError):
                    extract_features({**cfg, "device": "vulkan"}, frames, base, base / "out_bad")

            # Full workflow.run with features.device="cupy" inside device_context("cpu")
            demo_dir = base / "demo_case"
            req_path = demo.create_demo("tensile", demo_dir)
            req_data = json.loads(req_path.read_text(encoding="utf-8"))
            req_frames = []
            req_files = []
            with (demo_dir / "frames.csv").open("r", encoding="utf-8") as fh:
                import csv

                for row in csv.DictReader(fh):
                    idx = int(row["frame_index"])
                    if idx >= 10:
                        break
                    sp_name = f"wf_spec_{idx:02d}.csv"
                    z = (x - (2.0 + float(row["eps_hkl"]))) / 0.02
                    y = 10.0 + 100.0 * np.exp(-4.0 * np.log(2.0) * z * z)
                    np.savetxt(demo_dir / sp_name, np.c_[x, y], delimiter=",")
                    req_files.append({"frame_index": idx, "path": sp_name})
                    req_frames.append(row)
            req_data["features"] = {
                "type": "spectra",
                "axis": "d_A",
                "device": "cupy",
                "files": req_files,
                "windows": [{"id": "p1", "lower": 1.92, "upper": 2.08}],
            }
            custom_req = demo_dir / "experiment_features.json"
            custom_req.write_text(json.dumps(req_data), encoding="utf-8")
            with device_context("cpu"), patch.dict(sys.modules, {"cupy": None}):
                wf_res = workflow.run(custom_req, base / "wf_out")
            self.assertEqual(wf_res["status"], "completed")

            # _images respects device_context("cpu") over config["device"]="opencl"
            img_cfg = {
                "type": "images",
                "device": "opencl",
                "mask": None,
                "correct_solid_angle": False,
                "polarization_factor": None,
                "geometry": "missing.poni",
            }
            with device_context("cpu"):
                with patch("insitulink.preview.resolve_device_preference", wraps=resolve_device_preference) as spy_res:
                    with self.assertRaises(Exception):
                        _images(img_cfg, frames[:2], base, base / "img_out")
                    called_args = [c.args[0] for c in spy_res.call_args_list if c.args]
                    self.assertIn("cpu", called_args)

    def test_fit_peaks_batch_gpu_explicit_backend_probed_below_min_batch(self):
        x = np.linspace(1.9, 2.1, 41)
        y = np.exp(-((x - 2.0) / 0.02) ** 2)
        small_spectra = [(x, y)] * 4
        window = {"lower": 1.9, "upper": 2.1}

        with patch.dict(sys.modules, {"cupy": None}):
            with self.assertRaises(RuntimeError):
                fit_peaks_batch_gpu(small_spectra, window, device="cupy")
            with self.assertRaises(RuntimeError):
                fit_peaks_batch_gpu(small_spectra, window, device="cuda")
            self.assertIsNone(fit_peaks_batch_gpu(small_spectra, window, device="auto"))
            self.assertIsNone(fit_peaks_batch_gpu(small_spectra, window, device="cpu"))

        with patch("insitulink.gpu_backend.select_opencl_device", return_value=None):
            with self.assertRaises(RuntimeError):
                fit_peaks_batch_gpu(small_spectra, window, device="opencl")

    def test_cupy_oom_chunk_halving_clamps_to_remaining_slice(self):
        class _FakeOOM(MemoryError):
            pass

        fake_pool = SimpleNamespace(free_all_blocks=lambda: None)
        fake_cp = SimpleNamespace(
            cuda=SimpleNamespace(memory=SimpleNamespace(OutOfMemoryError=_FakeOOM)),
            get_default_memory_pool=lambda: fake_pool,
            asarray=lambda a, **_kw: np.asarray(a),
            empty=lambda n, **_kw: np.empty(n),
            asnumpy=lambda a: np.asarray(a),
            float64=np.float64,
            int32=np.int32,
        )
        fake_info = GPUBackendInfo(backend="cupy", device_name="FakeRTX")

        t = np.linspace(0.0, 40.0, 81)
        y = np.sin(0.2 * t)
        de = np.diff(y)
        shifts64 = np.linspace(-2.0, 2.0, 64)
        ref_xcorr = batched_shape_xcorr(t, y, 0.0, 40.0, shifts64, t, y, "continuous", 1.0, device="cpu")

        with (
            patch.dict(sys.modules, {"cupy": fake_cp}),
            patch("insitulink.gpu_backend.get_gpu_backend", return_value=fake_info),
            patch("insitulink.gpu_backend.estimate_vram_batch_size", return_value=65536),
        ):
            xcorr_sizes: list[int] = []

            def _oom_xcorr(_xp, _ft, _fy, sh_slice, *_args):
                xcorr_sizes.append(len(sh_slice))
                raise _FakeOOM("OOM")

            with patch("insitulink.gpu_backend._shape_xcorr_vectorized_xp", side_effect=_oom_xcorr):
                with self.assertRaises(_FakeOOM):
                    batched_shape_xcorr(t, y, 0.0, 40.0, shifts64, t, y, "continuous", 1.0, device="cupy")
            self.assertEqual(xcorr_sizes, [64, 32, 16])

            # Partial recovery at chunk=32 returns exact CPU result without duplicate retries
            from insitulink import gpu_backend as gb

            orig_xcorr = gb._shape_xcorr_vectorized_xp
            rec_sizes: list[int] = []

            def _oom_above_32(xp, ft, fy, sh_slice, *args):
                rec_sizes.append(len(sh_slice))
                if len(sh_slice) > 32:
                    raise _FakeOOM("OOM")
                return orig_xcorr(np, ft, fy, sh_slice, *args)

            with patch("insitulink.gpu_backend._shape_xcorr_vectorized_xp", side_effect=_oom_above_32):
                got_xcorr = batched_shape_xcorr(t, y, 0.0, 40.0, shifts64, t, y, "continuous", 1.0, device="cupy")
            self.assertEqual(rec_sizes, [64, 32, 32])
            np.testing.assert_allclose(got_xcorr, ref_xcorr, rtol=1e-12, atol=1e-12, equal_nan=True)

            el_sizes: list[int] = []

            def _oom_elastic(_xp, _te, _dfe, _tf, _ff, dt_slice, _min_pts):
                el_sizes.append(len(dt_slice))
                raise _FakeOOM("OOM")

            with patch("insitulink.gpu_backend._elastic_deriv_xcorr_xp", side_effect=_oom_elastic):
                with self.assertRaises(_FakeOOM):
                    batched_elastic_xcorr_dt(t, de, t, y, shifts64, min_points=4, device="cupy")
            self.assertEqual(el_sizes, [64, 32, 16])

            starts128 = np.linspace(1.0, 30.0, 128)
            ends128 = starts128 + 0.5
            exp_sizes: list[int] = []

            def _oom_exp_kernel(_grid, _block, k_args):
                exp_sizes.append(int(k_args[5]))
                raise _FakeOOM("OOM")

            with patch("insitulink.gpu_backend._get_cupy_exposure_kernel", return_value=_oom_exp_kernel):
                with self.assertRaises(_FakeOOM):
                    batched_exposure_stats(t, y, starts128, ends128, "continuous", 1.0, device="cupy")
            self.assertEqual(exp_sizes, [128, 64])

            exp_sizes_small: list[int] = []

            def _oom_exp_small(_grid, _block, k_args):
                exp_sizes_small.append(int(k_args[5]))
                raise _FakeOOM("OOM")

            with patch("insitulink.gpu_backend._get_cupy_exposure_kernel", return_value=_oom_exp_small):
                with self.assertRaises(_FakeOOM):
                    batched_exposure_stats(t, y, starts128[:60], ends128[:60], "continuous", 1.0, device="cupy")
            self.assertEqual(exp_sizes_small, [60])

    def test_is_oom_error_ignores_none_status_codes(self):
        class _FakeCLError(Exception):
            def __init__(self, code=None):
                self.code = code

        class _FakeCLMemoryError(_FakeCLError):
            pass

        fake_cl = SimpleNamespace(
            Error=_FakeCLError,
            MemoryError=_FakeCLMemoryError,
            status_code=SimpleNamespace(MEM_OBJECT_ALLOCATION_FAILURE=-4),
        )
        with patch.dict(sys.modules, {"pyopencl": fake_cl}):
            self.assertFalse(_is_oom_error(_FakeCLError(code=None)))
            self.assertFalse(_is_oom_error(_FakeCLError(code=-99)))
            self.assertTrue(_is_oom_error(_FakeCLError(code=-4)))
            self.assertTrue(_is_oom_error(_FakeCLMemoryError()))


if __name__ == "__main__":
    unittest.main()
