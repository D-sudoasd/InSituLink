"""Regression tests for atomic_text Windows transient PermissionError retries."""

import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from insitulink.storage import _REPLACE_RETRY_DELAYS, atomic_text


class AtomicTextTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)

    def test_transient_permission_error_recovers(self):
        real_replace = os.replace
        errors = [
            PermissionError(13, "access denied", None, 5),
            PermissionError(13, "sharing violation", None, 32),
            PermissionError(13, "lock violation", None, 33),
            PermissionError(5, "synthetic errno 5"),
        ]
        for index, transient in enumerate(errors):
            with self.subTest(case=index, winerror=getattr(transient, "winerror", None)):
                target = self.root / f"transient_{index}.json"
                target.write_text("old", encoding="utf-8")
                attempts = 0

                def flaky_replace(src, dst, *, _err=transient):
                    nonlocal attempts
                    attempts += 1
                    if attempts < 3:
                        raise _err
                    return real_replace(src, dst)

                with patch("insitulink.storage.os.replace", side_effect=flaky_replace), patch(
                    "insitulink.storage.time.sleep"
                ) as sleep_mock:
                    atomic_text(target, f"new-{index}")

                self.assertEqual(attempts, 3)
                self.assertEqual(sleep_mock.call_count, 2)
                self.assertEqual(target.read_text(encoding="utf-8"), f"new-{index}")
                self.assertEqual(list(self.root.glob(".insitulink-*")), [])

    def test_permanent_permission_error_exhausts_retries_and_cleans_temp(self):
        target = self.root / "locked.json"
        target.write_text("original", encoding="utf-8")
        err = PermissionError(13, "permanently denied", None, 5)

        with patch("insitulink.storage.os.replace", side_effect=err) as replace_mock, patch(
            "insitulink.storage.time.sleep"
        ) as sleep_mock:
            with self.assertRaises(PermissionError):
                atomic_text(target, "replacement")

        self.assertEqual(replace_mock.call_count, 1 + len(_REPLACE_RETRY_DELAYS))
        self.assertEqual(sleep_mock.call_count, len(_REPLACE_RETRY_DELAYS))
        self.assertEqual(target.read_text(encoding="utf-8"), "original")
        self.assertEqual(list(self.root.glob(".insitulink-*")), [])

    def test_directory_target_fails_fast_without_sleeping(self):
        target = self.root / "existing_dir"
        target.mkdir()

        with patch("insitulink.storage.time.sleep") as sleep_mock:
            with self.assertRaises((PermissionError, IsADirectoryError)):
                atomic_text(target, "x")

        self.assertEqual(sleep_mock.call_count, 0)
        self.assertTrue(target.is_dir())
        self.assertEqual(list(self.root.glob(".insitulink-*")), [])

    def test_non_retryable_winerror_fails_fast_without_sleeping(self):
        target = self.root / "non_retryable.json"
        err = PermissionError(13, "other winerror", None, 99)

        with patch("insitulink.storage.os.replace", side_effect=err) as replace_mock, patch(
            "insitulink.storage.time.sleep"
        ) as sleep_mock:
            with self.assertRaises(PermissionError):
                atomic_text(target, "x")

        self.assertEqual(replace_mock.call_count, 1)
        self.assertEqual(sleep_mock.call_count, 0)
        self.assertEqual(list(self.root.glob(".insitulink-*")), [])
