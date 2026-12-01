"""Competing runs and recovery of writer markers from either output format."""

import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import threading
import unittest
from unittest.mock import patch

from insitulink.errors import InputError
from insitulink.storage import output_lock


class OutputLockTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.marker = self.root / ".insitulink.lock"

    def test_competing_recovery_cannot_remove_a_new_writers_lock(self):
        self.marker.write_text(json.dumps({"pid": 2147483647}), encoding="utf-8")
        at_removal, release = threading.Event(), threading.Event()
        late_inside, finish = threading.Event(), threading.Event()
        unlink = Path.unlink
        errors = []

        def delayed_unlink(path, *args, **kwargs):
            if path == self.marker and threading.current_thread() is worker and not at_removal.is_set():
                at_removal.set()
                self.assertTrue(release.wait(5))
            return unlink(path, *args, **kwargs)

        def reclaim():
            try:
                with output_lock(self.root):
                    late_inside.set()
                    self.assertTrue(finish.wait(5))
            except Exception as exc:
                errors.append(exc)

        worker = threading.Thread(target=reclaim)
        with patch.object(Path, "unlink", delayed_unlink):
            worker.start()
            try:
                self.assertTrue(at_removal.wait(5))
                with self.assertRaises(InputError) as busy:
                    with output_lock(self.root):
                        release.set()
                        self.assertFalse(late_inside.wait(3), "Two writers entered the same result directory")
                self.assertEqual(busy.exception.code, "output_locked")
            finally:
                release.set()
                finish.set()
                worker.join(5)
        self.assertFalse(worker.is_alive())
        self.assertTrue(late_inside.is_set())
        self.assertEqual(errors, [])
        self.assertFalse(self.marker.exists())

    def test_live_legacy_writer_is_respected_and_crashed_current_writer_is_recoverable(self):
        owner = {"pid": os.getpid()}
        self.marker.write_text(json.dumps(owner), encoding="utf-8")
        with self.assertRaises(InputError) as busy:
            with output_lock(self.root):
                self.fail("Live legacy writer was replaced")
        self.assertEqual(busy.exception.details.get("pid"), owner["pid"])
        self.assertEqual(json.loads(self.marker.read_text(encoding="utf-8")), owner)
        self.marker.unlink()

        script = ("import os, sys\nfrom insitulink.storage import output_lock\n"
                  "with output_lock(sys.argv[1]): os._exit(23)\n")
        crashed = subprocess.run([sys.executable, "-c", script, str(self.root)], timeout=20)
        self.assertEqual(crashed.returncode, 23)
        with output_lock(self.root):
            self.assertTrue(self.marker.exists())
        self.assertFalse(self.marker.exists())

    def test_independent_writer_process_cannot_enter_an_active_directory(self):
        script = ("import sys\nfrom insitulink.errors import InputError\n"
                  "from insitulink.storage import output_lock\n"
                  "try:\n    with output_lock(sys.argv[1]): pass\n"
                  "except InputError as error:\n    sys.exit(2 if error.code == 'output_locked' else 1)\n")
        with output_lock(self.root):
            other = subprocess.run([sys.executable, "-c", script, str(self.root)], timeout=20)
            self.assertEqual(other.returncode, 2)
        self.assertFalse(self.marker.exists())

    def test_output_lock_creates_missing_parents_and_ignores_missing_marker_on_exit(self):
        nested = self.root / "missing" / "nested" / "results"
        with output_lock(nested):
            marker = nested / ".insitulink.lock"
            self.assertTrue(marker.is_dir())
            marker.rmdir()
        self.assertTrue((nested / ".insitulink" / "writer.lock").is_file())

    @unittest.skipUnless(os.name == "nt", "Windows-specific PID liveness check")
    def test_windows_alive_handles_large_unsigned_pid_without_overflow(self):
        from insitulink.storage import _alive

        self.assertTrue(_alive(os.getpid()))
        self.assertFalse(_alive(3_000_000_000))
        self.assertFalse(_alive(2**32 + os.getpid()))

    def test_alive_rejects_nonpositive_bool_and_out_of_range_pids(self):
        from insitulink.storage import _alive

        self.assertFalse(_alive(0))
        self.assertFalse(_alive(-1))
        self.assertFalse(_alive(True))
        self.assertFalse(_alive(2**32 + os.getpid()))
