"""Unit tests for default-on discrete GPU acceleration and CPU fallback."""

from __future__ import annotations

import importlib.util
import os
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from insitulink import cli
from insitulink.gpu_backend import (
    batched_shape_xcorr,
    device_context,
    estimate_vram_batch_size,
    get_gpu_backend,
    get_pyfai_method,
    resolve_device_preference,
    select_opencl_device,
)
from insitulink.numerics import elastic_xcorr_veto, sample_channel, sample_channel_arrays
from insitulink.preview import extract_features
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
                for rc, rd in zip(rows_cpu, rows_dev):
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


if __name__ == "__main__":
    unittest.main()
