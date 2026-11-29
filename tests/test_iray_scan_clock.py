"""Synthetic scan-span, sector, continuation and strain-flag contracts.

Numbers are planted. This file does not read beamtime arrays.
"""

import json
import tempfile
import unittest
from decimal import Decimal
from importlib.util import find_spec
from pathlib import Path

import numpy as np

from insitulink.numerics import resolve_clock
from insitulink.workflow import resume, run
from strainlink.time_align import resolve_event_dt


def event_fixture(onsets=(12,), offset=4, roles=None):
    """40-frame force ramp. Detected positive onsets are one sample after the kink."""
    mids = np.arange(40, dtype=float)
    source_t = np.arange(80, dtype=float) - 20
    frames = [dict(index=i, t_mid_s=float(t), t_start_s=float(t - 0.1), exposure_s=0.2)
              for i, t in enumerate(mids)]
    source_y = np.maximum(source_t - (12 + offset), 0)
    roles = list(roles or ["sector"] * len(onsets))
    signals = [dict(id=f"sector-{i}", role=roles[i], t_s=mids.tolist(),
                    values=np.maximum(mids - onset, 0).tolist(), valid=[True] * len(mids))
               for i, onset in enumerate(onsets)]
    source = dict(t_s=source_t.tolist(),
                  channels={"force": {"values": source_y.tolist(), "unit": "N"}},
                  clock={"method": "event", "channel": "force", "min_elastic_strain": 1e-3})
    return frames, source, {"signals": signals, "metadata": {}}, mids


def _scan_frames():
    step = 185 / 159
    t_start = [i * step for i in range(160)]
    t_mid = [t + 0.15 for t in t_start]
    frames = [dict(index=i, t_mid_s=t_mid[i], t_start_s=t_start[i], exposure_s=0.3) for i in range(160)]
    return frames, t_mid


def _force_on_5397():
    """Eight-sample baseline, then a sample exactly at 5.397 that leaves baseline."""
    pre = np.arange(-40.0, 5.397, 0.5)
    pre = pre[pre < 5.397 - 1e-9]
    times = np.concatenate([pre, [5.397], np.arange(5.397 + 0.5, 220.0, 0.5)])
    values = np.where(times < 5.397 - 1e-12, 0.0, times - 5.397 + 1.0)
    return times, values


def scan_span_case(*, nominal_period=True):
    frames, t_mid = _scan_frames()
    times, force = _force_on_5397()
    # Wall dt maps frame 27 onto the force sample at 5.397. Value there is already 1.
    signal = [0.0 if i < 27 else (t_mid[i] - t_mid[27] + 1.0) for i in range(160)]
    clock = dict(method="scan_span", start_s=0, end_s=185, exposure_s=0.3, n=160,
                 channel="force", baseline_samples=8, min_elastic_strain=1e-3)
    if nominal_period:
        clock["nominal_period_s"] = 1
    source = dict(t_s=times.tolist(), channels={"force": {"values": force.tolist(), "unit": "N"}}, clock=clock)
    features = {"signals": [dict(id="sector-0", role="sector", t_s=t_mid, values=signal, valid=[True] * 160)],
                "metadata": {}}
    return frames, source, features


def _continuation_parts(force_at_zero, *, link=True, reason="onset_missing"):
    clock = {"method": "event", "channel": "force", "wall_start_s": 1016}
    if link:
        clock["continuation_of"] = "parent-source"
        clock["parent_wall_span"] = {
            "source_id": "parent-source", "local_dt_s": 20.0, "uncertainty_s": 1.89,
            "wall_start_s": 1000, "preload": 1,
        }
    source = {
        "id": "child-scan" if link else "sampleA-1",
        "path": "scans/sample_0002",
        "t_s": [0.0, 1.0, 2.0, 3.0],
        "time_origin_s": "0",
        "channels": {"force": {"values": [float(force_at_zero), 6.0, 7.0, 8.0], "unit": "N"}},
        "clock": clock,
        "metadata": {"source": "scans/sample_0002"},
    }
    decision = {"status": "needs_input", "method": "event", "reason": reason, "dt_s": None,
                "candidate_dt_s": None, "uncertainty_s": None, "evidence": {}}
    frames = [dict(time_origin_s="0", index=0, t_mid_s=0.0, t_start_s=0.0, exposure_s=0.2)]
    return decision, source, frames


class SectorClockTests(unittest.TestCase):
    def test_conflicting_positive_sectors_stay_unresolved(self):
        frames, source, features, _ = event_fixture(onsets=(12, 18), roles=("sector", "sector"))
        result = resolve_clock(frames, source, features, "tensile")
        self.assertEqual(result["status"], "needs_input")
        self.assertIsNone(result["dt_s"])
        self.assertEqual(result["reason"], "conflicting_feature_events")
        self.assertEqual(len(result["evidence"]["signal_events"]), 2)

    def test_reversing_sector_does_not_veto_the_load_tracker(self):
        frames, source, features, mids = event_fixture(onsets=(12,))
        reversing = [0.0] * len(mids)
        # Above 1e-3 for a few samples, then back to baseline through the rest of the 40 s record.
        reversing[20:24] = [0.004, 0.008, 0.006, 0.003]
        features["signals"].append(dict(id="reversing", role="sector", t_s=mids.tolist(),
                                         values=reversing, valid=[True] * len(mids)))
        result = resolve_clock(frames, source, features, "tensile")
        self.assertEqual(result["status"], "resolved")
        self.assertIsNotNone(result["dt_s"])
        self.assertEqual(result["dt_s"], 4)
        self.assertNotEqual(result["dt_s"], -3)
        self.assertNotEqual(result["reason"], "conflicting_feature_events")

    def test_poisson_control_does_not_veto(self):
        frames, source, features, mids = event_fixture(onsets=(12,))
        negative = (-np.maximum(mids - 18, 0)).tolist()
        features["signals"].append(dict(id="poisson", role="control", control="contraction",
                                         t_s=mids.tolist(), values=negative, valid=[True] * len(mids)))
        result = resolve_clock(frames, source, features, "tensile")
        self.assertEqual(result["status"], "resolved")
        self.assertEqual(result["dt_s"], 4)
        self.assertNotEqual(result["reason"], "conflicting_feature_events")
        self.assertIsNotNone(result["dt_s"])


class ScanSpanTests(unittest.TestCase):
    @unittest.skipUnless(find_spec("h5py"), "h5py is needed for HDF5 metadata")
    def test_hdf5_scan_span_preserves_physical_count_and_measured_timestamps(self):
        import h5py
        from insitulink.errors import InputError
        from insitulink.inputs import read_frames

        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            path = root / "detector.h5"
            with h5py.File(path, "w") as handle:
                handle.create_dataset("data", shape=(4, 2, 2), dtype="u2")
            config = {"type": "hdf5", "path": str(path), "data_dataset": "/data", "start_dataset": "/start",
                      "scan_span": {"confirmed": True, "start_s": 10, "end_s": 16, "exposure_s": 0.4, "n": 4}}
            rows, meta = read_frames(config, root)
            self.assertEqual(meta["data_frame_count"], 4)
            self.assertEqual(meta["frame_count_source"], "data_dataset")
            self.assertEqual([row["t_mid_s"] for row in rows], [10.2, 12.2, 14.2, 16.2])
            self.assertEqual([row["frame_index"] for row in rows], [0, 1, 2, 3])
            with self.assertRaises(InputError) as count_error:
                read_frames({**config, "scan_span": {**config["scan_span"], "n": 5}}, root)
            self.assertEqual(count_error.exception.code, "scan_span_count_mismatch")
            with h5py.File(path, "a") as handle:
                handle["start"] = 10.0
            with self.assertRaises(InputError) as time_error:
                read_frames(config, root)
            self.assertEqual(time_error.exception.code, "scan_span_conflicts_with_measured_times")

    def test_wall_times_follow_acquisition_order_across_file_local_indices(self):
        from insitulink.inputs import read_frames

        with tempfile.TemporaryDirectory() as temp:
            frames, metadata = read_frames({
                "data": [{"source_file": path, "frame_index": index}
                         for path, index in [("first.h5", 8), ("first.h5", 9),
                                             ("next.h5", 0), ("next.h5", 1)]],
                "scan_span": {"confirmed": True, "start_s": 10, "end_s": 16,
                              "exposure_s": 0.4, "n": 4},
            }, Path(temp))

        self.assertEqual([f["frame_index"] for f in frames], [8, 9, 0, 1])
        self.assertEqual([f["t_start_s"] for f in frames], [10, 12, 14, 16])
        self.assertEqual(metadata["nonmonotonic_rows"], [])
        self.assertEqual(metadata["duplicate_time_rows"], [])

    def test_run_uses_nonzero_detector_origin_for_scan_span(self):
        _, source, features = scan_span_case()
        origin = Decimal("1700000000.000000123")
        span = {**source["clock"], "start_s": str(origin), "end_s": str(origin + 185)}
        values = features["signals"][0]["values"]
        request = {
            "schema_version": 1, "experiment": "tensile",
            "frames": {"data": [{"frame_index": i, "eps_hkl": v} for i, v in enumerate(values)],
                       "scan_span": {"confirmed": True, **span}},
            "sources": [{"id": "mechanics", "time_column": "t",
                         "data": [{"t": str(origin + Decimal(str(t))), "force": y}
                                  for t, y in zip(source["t_s"], source["channels"]["force"]["values"])],
                         "channels": [{"name": "force", "unit": "N"}], "clock": span}],
        }
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            path = root / "request.json"
            path.write_text(json.dumps(request), encoding="utf-8")
            status = run(path, root / "out")
            self.assertEqual(status["status"], "completed", status["issues"])
            decision = status["decisions"]["mechanics"]
            self.assertEqual(decision["reason"], "scan_span_wall_clock")
            self.assertAlmostEqual(decision["dt_s"], -26.16809433962264, places=9)
            self.assertAlmostEqual(decision["evidence"]["dt_wall_s"], decision["dt_s"], places=9)
            self.assertAlmostEqual(decision["evidence"]["local_dt_wall_s"], decision["local_dt_s"], places=9)
            self.assertEqual(Decimal(decision["evidence"]["time_coordinates"]["frame_origin_s"]), origin)

            request["sources"][0]["clock"]["confirmed"] = False
            path.write_text(json.dumps(request), encoding="utf-8")
            pending = resume(root / "out")
            self.assertEqual(pending["status"], "needs_input")
            self.assertFalse(pending["ready_for_integration"])
            self.assertIsNone(pending["decisions"]["mechanics"]["dt_s"])
            self.assertAlmostEqual(pending["decisions"]["mechanics"]["candidate_dt_s"], decision["dt_s"], places=9)
            records = json.loads((root / "out" / "frame_records.json").read_text(encoding="utf-8"))["frames"]
            self.assertEqual(len(records), len(values))
            self.assertTrue(all(r["devices"]["mechanics"]["parameters"]["force"]["mid"] is None for r in records))

    def test_wall_span_keeps_thermal_and_unconfirmed_waveforms_as_candidates(self):
        for experiment, channel_experiment, reason in (
                ("thermal", None, "thermal_response_is_not_clock_evidence"),
                ("tensile", "thermal", "thermal_response_is_not_clock_evidence"),
                ("generic", None, "same_event_confirmation_required")):
            with self.subTest(experiment=experiment, channel_experiment=channel_experiment):
                frames, source, features = scan_span_case()
                if channel_experiment:
                    source["channels"]["force"]["experiment"] = channel_experiment
                if reason.startswith("thermal"):
                    source["clock"]["confirmed_same_event"] = True
                decision = resolve_clock(frames, source, features, experiment)
                self.assertEqual(decision["status"], "needs_input")
                self.assertEqual(decision["reason"], reason)
                self.assertIsNone(decision["dt_s"])
                self.assertAlmostEqual(decision["candidate_dt_s"], -26.16809433962264, places=9)
                self.assertNotIn("published_clock", decision["evidence"])

    def test_explicitly_unconfirmed_device_retains_each_waveform_candidate(self):
        frames, source, features, _ = event_fixture()
        examples = [(frames, source, features, 4.0), (*scan_span_case(), -26.16809433962264)]
        for frames, source, features, expected in examples:
            with self.subTest(method=source["clock"]["method"]):
                source["clock"].update(confirmed=False, evidence="Source log records candidate-only synchronization")
                decision = resolve_clock(frames, source, features, "tensile")
                self.assertEqual(decision["status"], "needs_input")
                self.assertIsNone(decision["dt_s"])
                self.assertAlmostEqual(decision["candidate_dt_s"], expected, places=9)
                self.assertEqual(decision["reason"], "clock_explicitly_unconfirmed")
                self.assertEqual(decision["evidence"]["confirmation_note"], source["clock"]["evidence"])
                self.assertNotIn("published_clock", decision["evidence"])

    def test_wall_span_high_shape_cannot_resolve_noise_sensitive_load_onset(self):
        frames, source, features = scan_span_case()
        force = np.maximum(np.asarray(source["t_s"]) - 5.0, 0)
        force[:8] = [0.0, 0.3, -0.3, 0.2, -0.4, 0.0, 0.2, 0.0]
        source["channels"]["force"]["values"] = force.tolist()
        source["clock"].update(confirmed=False, evidence="Independent clock is unavailable")
        decision = resolve_clock(frames, source, features, "tensile")
        self.assertEqual(decision["reason"], "event_threshold_timing_ambiguous")
        self.assertIsNone(decision["dt_s"])
        self.assertIsNotNone(decision["candidate_dt_s"])
        self.assertTrue(decision["evidence"]["source_event"]["threshold_timing_ambiguous"])
        self.assertGreaterEqual(decision["evidence"]["shape_r_wall"], 0.95)
        self.assertGreaterEqual(decision["evidence"]["shape_r_nominal"], 0.95)
        self.assertFalse(decision["evidence"]["clock_confirmed"])
        self.assertEqual(decision["evidence"]["confirmation_note"], source["clock"]["evidence"])

    def test_scan_span_publishes_wall_clock_and_period_uncertainty(self):
        frames, source, features = scan_span_case()
        result = resolve_clock(frames, source, features, "tensile")
        self.assertEqual(result["reason"], "scan_span_wall_clock")
        self.assertEqual(result["status"], "resolved")
        self.assertAlmostEqual(result["dt_s"], -26.16809433962264, places=9)
        self.assertAlmostEqual(result["uncertainty_s"], 4.415094339622642, places=9)
        self.assertIs(result["evidence"]["clocks_stretched"], False)
        self.assertIs(result["evidence"]["used_nominal_period_as_clock"], False)
        self.assertEqual(result["evidence"]["published_clock"], "wall_span")

    def test_scan_span_missing_nominal_period_is_unresolved(self):
        frames, source, features = scan_span_case(nominal_period=False)
        result = resolve_clock(frames, source, features, "tensile")
        self.assertIsNone(result["dt_s"])
        self.assertEqual(result["reason"], "scan_span_fields_missing")
        self.assertNotEqual(result["status"], "resolved")


class ContinuationTests(unittest.TestCase):
    def test_explicitly_unconfirmed_device_does_not_inherit_parent_offset(self):
        from insitulink.workflow_inputs import apply_continuation

        decision, source, frames = _continuation_parts(5.0, reason="onset_missing")
        source["clock"]["confirmed"] = False
        result = apply_continuation(decision, source, frames)
        self.assertEqual(result["status"], "needs_input")
        self.assertIsNone(result["dt_s"])

    def test_continuation_requires_an_explicit_field(self):
        from insitulink.workflow_inputs import apply_continuation

        for reason in ("source_onset_missing", "onset_missing"):
            with self.subTest(reason=reason):
                decision, source, frames = _continuation_parts(5.0, link=False, reason=reason)
                self.assertNotIn("continuation_of", source["clock"])
                self.assertNotIn("continuation_of", decision)
                self.assertTrue(str(source["path"]).endswith("_0002"))
                self.assertEqual(source["id"], "sampleA-1")
                result = apply_continuation(decision, source, frames)
                self.assertEqual(result["status"], "needs_input")
                self.assertEqual(result["reason"], reason)
                self.assertEqual(result.get("method"), "event")
                self.assertNotEqual(result.get("method"), "continuation")
                self.assertIsNone(result["dt_s"])
                self.assertIsNone(result.get("candidate_dt_s"))

    def test_continuation_adds_the_wall_gap_once(self):
        from insitulink.workflow_inputs import apply_continuation

        decision, source, frames = _continuation_parts(5.0, link=True, reason="onset_missing")
        self.assertEqual(source["clock"]["continuation_of"], source["clock"]["parent_wall_span"]["source_id"])
        self.assertGreater(source["channels"]["force"]["values"][0], source["clock"]["parent_wall_span"]["preload"])
        result = apply_continuation(decision, source, frames)
        self.assertEqual(result["status"], "resolved")
        self.assertEqual(result["method"], "continuation")
        self.assertEqual(result["reason"], "continuation_of_published_wall_span")
        self.assertEqual(result["local_dt_s"], 36.0)
        self.assertEqual(result["dt_s"], 36.0)
        self.assertNotEqual(result["dt_s"], 20.0)
        self.assertNotEqual(result["dt_s"], 52.0)
        self.assertAlmostEqual(result["uncertainty_s"], 2.89, places=9)
        self.assertIs(result["evidence"]["filename_used"], False)
        self.assertIs(result["evidence"]["frame_indices_merged"], False)

    def test_continuation_rejected_when_join_force_is_not_above_preload(self):
        from insitulink.workflow_inputs import apply_continuation

        decision, source, frames = _continuation_parts(1.0, link=True, reason="onset_missing")
        self.assertEqual(source["channels"]["force"]["values"][0], source["clock"]["parent_wall_span"]["preload"])
        result = apply_continuation(decision, source, frames)
        self.assertIsNone(result["dt_s"])
        self.assertIsNone(result["candidate_dt_s"])
        self.assertNotEqual(result.get("method"), "continuation")
        self.assertNotEqual(result["status"], "resolved")


class LegacyAndStrainTests(unittest.TestCase):
    def test_legacy_unresolved_dt_stays_zero(self):
        t_mid = np.linspace(0.0, 30.0, 40)
        eps = np.zeros_like(t_mid)
        t_force = np.linspace(0.0, 40.0, 80)
        force = np.maximum(t_force - 12.0, 0.0)
        result = resolve_event_dt(t_mid, eps, t_force, 20, force=force)
        self.assertEqual(result["dt_s"], 0.0)
        self.assertTrue(result["onset_unresolved"])
        self.assertIsNotNone(result["dt_s"])

    def test_strain_flags_do_not_replace_values(self):
        from insitulink.strain_reliability import strain_reliability, stress_identity

        stuck = [0.200, 0.200, 0.201, 0.200, 0.200, 0.201]
        original = list(stuck)
        stuck_flags = strain_reliability({"strain": {"values": stuck, "unit": "1"}})["flags"]
        self.assertIn("stuck", stuck_flags)
        self.assertEqual(stuck, original)

        signed = [0, 0.2, 0.4, -0.2, -1.0, -1.6]
        signed_flags = strain_reliability({"strain": {"values": signed, "unit": "1"}})["flags"]
        self.assertIn("sign_or_runaway", signed_flags)
        self.assertEqual(signed, [0, 0.2, 0.4, -0.2, -1.0, -1.6])

        offset = [24.8, 24.9, 25.0, 25.0, 25.1, 25.2]
        self.assertAlmostEqual(max(offset) - min(offset), 0.4)
        offset_flags = strain_reliability({"strain": {"values": offset, "unit": "1"}})["flags"]
        self.assertIn("offset_removed", offset_flags)
        self.assertEqual(offset, [24.8, 24.9, 25.0, 25.0, 25.1, 25.2])

        extension = [0.0, 2.5, 5.0, 7.5, 10.0]
        crosshead = [0.0, 0.25, 0.5, 0.75, 1.0]
        self.assertAlmostEqual(max(extension) - min(extension), 10)
        self.assertAlmostEqual(max(crosshead) - min(crosshead), 1)
        compared = strain_reliability({
            "strain": {"values": [0.0, 0.01, 0.02, 0.03, 0.04, 0.05], "unit": "1"},
            "extension": {"values": extension, "unit": "mm"},
            "crosshead": {"values": crosshead, "unit": "mm"},
        })["flags"]
        self.assertIn("large_vs_crosshead", compared)
        self.assertEqual(extension, [0.0, 2.5, 5.0, 7.5, 10.0])
        self.assertEqual(crosshead, [0.0, 0.25, 0.5, 0.75, 1.0])

        force = [10.0, 20.0, 30.0, 40.0, 50.0, 60.0]
        area = 2.0
        matching = [value / area for value in force]
        self.assertIsNone(stress_identity(matching, force, area))
        self.assertEqual(stress_identity([1.0, 2.0, 3.0, 4.0, 5.0, 6.0], force, area),
                         "stress_identity_unresolved")


class ArchivedAndOutsideTests(unittest.TestCase):
    def test_archived_scan_does_not_require_the_file(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            missing = root / "archived" / "frames_missing.csv"
            request = {
                "schema_version": 1,
                "experiment": "tensile",
                "frames": {"type": "table", "archived": True, "path": str(missing)},
                "sources": [{
                    "id": "mechanics",
                    "time_column": "time",
                    "time": {"unit": "s"},
                    "data": [{"time": 0.0, "force": 0.0}, {"time": 1.0, "force": 1.0}],
                    "channels": [{"name": "force", "column": "force", "unit": "N", "kind": "continuous"}],
                    "clock": {"method": "shared", "confirmed": False, "evidence": ""},
                }],
            }
            path = root / "experiment.json"
            path.write_text(json.dumps(request), encoding="utf-8")
            self.assertFalse(missing.exists())
            status = run(path, root / "out")
            codes = [issue.get("code") for issue in status.get("issues", [])]
            self.assertEqual(status["status"], "needs_input", status.get("issues"))
            self.assertIn("archived_scan_skipped", codes)
            for code in codes:
                self.assertNotIn(code, {"unreadable_input", "missing_input", "missing_frames", "preview_missing_file"})
            self.assertFalse(missing.exists())

    def test_outside_record_stress_stays_empty(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            request = {
                "schema_version": 1,
                "experiment": "tensile",
                "frames": {
                    "time": {"unit": "s"},
                    "data": [
                        {"frame_index": 0, "t_start_s": 0.5, "exposure_s": 0.4},
                        {"frame_index": 1, "t_start_s": 1.5, "exposure_s": 0.4},
                        {"frame_index": 2, "t_start_s": 4.5, "exposure_s": 0.4},
                    ],
                },
                "sources": [{
                    "id": "mechanics",
                    "time_column": "time",
                    "time": {"unit": "s"},
                    "data": [
                        {"time": 0.0, "force": 0.0, "stress": 0.0},
                        {"time": 1.0, "force": 10.0, "stress": 10.0},
                        {"time": 2.0, "force": 20.0, "stress": 20.0},
                        {"time": 3.0, "force": 30.0, "stress": 30.0},
                        {"time": 4.0, "force": 40.0, "stress": 40.0},
                    ],
                    "channels": [
                        {"name": "force", "unit": "N", "kind": "continuous"},
                        {"name": "stress", "unit": "MPa", "kind": "continuous"},
                    ],
                    "clock": {
                        "method": "shared",
                        "confirmed": True,
                        "evidence": "Verified common clock and common origin",
                    },
                }],
            }
            path = root / "experiment.json"
            path.write_text(json.dumps(request), encoding="utf-8")
            output = root / "out"
            status = run(path, output)
            self.assertEqual(status["decisions"]["mechanics"]["status"], "resolved", status.get("issues"))
            records = json.loads((output / "frame_records.json").read_text(encoding="utf-8"))
            last = records["frames"][-1]
            self.assertEqual(last["frame_index"], 2)
            stress = last["devices"]["mechanics"]["parameters"]["stress"]
            for key in ("mid", "mean", "min", "max"):
                self.assertIsNone(stress[key])
                self.assertNotEqual(stress[key], 40.0)
            early = records["frames"][0]["devices"]["mechanics"]["parameters"]["stress"]["mid"]
            self.assertIsInstance(early, float)
