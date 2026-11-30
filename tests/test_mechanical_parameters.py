"""Exercise mechanical parameter checks through alignment, delivery and resume."""

import json
import tempfile
import unittest
from pathlib import Path

from insitulink.workflow import resume, run


class MechanicalParameterTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.path = self.root / "request.json"
        self.output = self.root / "out"
        self.source = {
            "id": "mechanics", "time_column": "t",
            "clock": {"method": "shared", "confirmed": True, "evidence": "Synthetic shared trigger and origin"},
            "data": [{"t": i, "force": (i + 1) / 100, "area": 0.02, "stress": (i + 1) * 5,
                      "strain": 0, "axial": i / 10} for i in range(8)],
            "channels": [{"name": "force", "unit": "kN"}, {"name": "area", "unit": "cm²"},
                         {"name": "stress", "unit": "MPa"}, {"name": "strain", "unit": "%"},
                         {"name": "axial", "role": "strain", "unit": "%"}],
        }
        self.request = {"schema_version": 1, "experiment": "tensile", "sources": [self.source],
                        "frames": {"data": [{"t_start_s": -0.25, "exposure_s": 1},
                                            {"t_start_s": 1, "exposure_s": 1},
                                            {"t_start_s": 8, "exposure_s": 1}]}}

    def save(self):
        self.path.write_text(json.dumps(self.request), encoding="utf-8")

    def records(self):
        return json.loads((self.output / "frame_records.json").read_text(encoding="utf-8"))["frames"]

    def test_dimensional_identity_preserves_declared_values_and_rechecks_units_on_resume(self):
        self.save()
        state = run(self.path, self.output)
        self.assertEqual(state["status"], "completed", state["issues"])
        sample = self.records()[1]["devices"]["mechanics"]["parameters"]
        self.assertEqual((sample["stress"]["mid"], sample["stress"]["unit"]), (12.5, "MPa"))
        self.assertEqual((sample["force"]["mid"], sample["force"]["unit"]), (0.025, "kN"))
        self.source["channels"][2]["unit"] = "N/mm^2"
        self.save()
        self.assertEqual(resume(self.output)["status"], "completed")
        compound = self.records()[1]["devices"]["mechanics"]["parameters"]["stress"]
        self.assertEqual((compound["mid"], compound["unit"]), (12.5, "N/mm^2"))
        self.source["channels"][0]["unit"] = "N"
        self.save()
        bad = resume(self.output)
        self.assertEqual(bad["status"], "needs_input")
        stress = self.records()[1]["devices"]["mechanics"]["parameters"]["stress"]
        self.assertFalse(stress["valid"])
        self.assertIsNone(stress["mid"])
        self.assertEqual(stress["phase"], "unknown")
        self.assertTrue(stress["phase_exposure"]["unsupported"])
        self.assertEqual(stress["phase_exposure"]["phases"], [])
        self.assertIn("stress_identity_unresolved", stress["flags"])

    def test_strain_flags_and_partial_exposure_midpoint_belong_to_their_channel(self):
        self.source["channels"] = self.source["channels"][3:]
        self.save()
        state = run(self.path, self.output)
        self.assertEqual(state["status"], "completed", state["issues"])
        first, middle, last = [r["devices"]["mechanics"]["parameters"] for r in self.records()]
        self.assertIn("stuck", middle["strain"]["flags"])
        self.assertNotIn("stuck", middle["axial"]["flags"])
        self.assertNotIn("stuck", middle["axial"]["provenance"]["strain_reliability"]["flags"])
        self.assertAlmostEqual(first["axial"]["mid"], 0.025)
        self.assertIsNone(first["axial"]["mean"])
        self.assertFalse(first["axial"]["valid"])
        self.assertIn("before_record", first["axial"]["flags"])
        self.assertNotIn("outside_record", first["axial"]["flags"])
        self.assertIn("outside_record", last["axial"]["flags"])
        self.assertIsNone(last["axial"]["mid"])

    def test_scale_coincidence_with_unsupported_or_nonphysical_area_cannot_verify_stress(self):
        for bad_unit, area in [("pixel²", 2.0), ("mm²", -2.0)]:
            with self.subTest(unit=bad_unit, area=area):
                self.source["channels"][0]["unit"] = "N"
                self.source["channels"][1]["unit"] = bad_unit
                for row in self.source["data"]:
                    row["force"] = (row["t"] + 1) * 10
                    row["area"] = area
                    row["stress"] = row["force"] / area
                self.save()
                state = run(self.path, self.output)
                self.assertEqual(state["status"], "needs_input")
                self.assertIn("stress_identity_unresolved", [i["code"] for i in state["issues"]])
                self.assertIsNone(self.records()[1]["devices"]["mechanics"]["parameters"]["stress"]["mid"])
