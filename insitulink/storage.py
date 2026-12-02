"""Atomic local artifacts and content-bound stage receipts."""

from __future__ import annotations

from contextlib import contextmanager
import hashlib
from importlib import metadata
import json
import math
import os
from pathlib import Path
import tempfile
import time

import numpy as np

from .errors import InputError


def json_value(value):
    if isinstance(value, bytes):
        return value.decode("utf-8")
    if isinstance(value, dict):
        return {str(k): json_value(v) for k, v in value.items()}
    if isinstance(value, (list, tuple, np.ndarray)):
        return [json_value(v) for v in value]
    if isinstance(value, (bool, np.bool_)):
        return bool(value)
    if isinstance(value, (int, np.integer)):
        return int(value)
    if isinstance(value, (float, np.floating)):
        return float(value) if math.isfinite(value) else None
    if isinstance(value, Path):
        return str(value)
    return value


def canonical(value):
    return json.dumps(json_value(value), sort_keys=True, ensure_ascii=False, allow_nan=False, separators=(",", ":"))


def digest(value):
    return hashlib.sha256(canonical(value).encode("utf-8")).hexdigest()


_WIN_RETRY_ERRNOS = frozenset({5, 32, 33})
_REPLACE_RETRY_DELAYS = (0.02, 0.04, 0.08, 0.16, 0.32)


def _is_retryable_replace_error(exc, path):
    if path.is_dir():
        return False
    winerror = getattr(exc, "winerror", None)
    if winerror is not None:
        return winerror in _WIN_RETRY_ERRNOS
    return os.name == "nt" or getattr(exc, "errno", None) in _WIN_RETRY_ERRNOS


def _replace_with_retry(source, target):
    for delay in (*_REPLACE_RETRY_DELAYS, None):
        try:
            os.replace(source, target)
            return
        except PermissionError as exc:
            if delay is None or not _is_retryable_replace_error(exc, target):
                raise
            time.sleep(delay)


def atomic_text(path, content):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary = tempfile.mkstemp(prefix=".insitulink-", dir=path.parent)
    fd_owned = False
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8", newline="") as stream:
            fd_owned = True
            stream.write(content)
        _replace_with_retry(temporary, path)
    finally:
        if not fd_owned:
            try:
                os.close(descriptor)
            except OSError:
                pass
        if os.path.exists(temporary):
            try:
                os.unlink(temporary)
            except OSError:
                pass


def write_json(path, value):
    atomic_text(path, json.dumps(json_value(value), ensure_ascii=False, indent=2, allow_nan=False) + "\n")


class FileDigests:
    """Hash each unchanged file once per invocation, checking for concurrent writes."""

    def __init__(self):
        self.values = {}
        self.snapshots = {}

    @staticmethod
    def _signature(stat):
        return (stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns, stat.st_ino)

    def capture(self, path):
        """Return immutable table/request bytes and the digest of those exact bytes."""
        path = Path(path).resolve()
        try:
            before = self._signature(path.stat())
            key = (str(path), before)
            if key not in self.snapshots:
                data = path.read_bytes()
                if before != self._signature(path.stat()):
                    raise InputError(f"Input changed while being read: {path}", "input_changed")
                self.snapshots[key] = data
                self.values[key] = hashlib.sha256(data).hexdigest()
            return self.snapshots[key], {"path": str(path), "sha256": self.values[key]}
        except OSError as exc:
            raise InputError(f"Cannot read input {path}: {exc}", "unreadable_input") from exc

    def file(self, path, *, force=False):
        path = Path(path).resolve()
        try:
            before = path.stat()
            signature = self._signature(before)
            key = (str(path), signature)
            if force or key not in self.values:
                checksum = hashlib.sha256()
                with path.open("rb") as stream:
                    for block in iter(lambda: stream.read(1024 * 1024), b""):
                        checksum.update(block)
                after = path.stat()
                if signature != self._signature(after):
                    raise InputError(f"Input changed while being read: {path}", "input_changed")
                self.values[key] = checksum.hexdigest()
            return {"path": str(path), "sha256": self.values[key]}
        except OSError as exc:
            raise InputError(f"Cannot read input {path}: {exc}", "unreadable_input") from exc


class Stages:
    def __init__(self, output, state, files):
        self.root = Path(output) / ".insitulink" / "cache"
        self.output = Path(output)
        self.state = state
        self.files = files

    def run(self, name, binding, function, modules, *, cacheable=True):
        code = [self.files.file(Path(__file__).parent / module) for module in dict.fromkeys(modules + ["storage.py", "errors.py", "__init__.py"])]
        packages = {"numpy"}
        if "inputs.py" in modules:
            packages.update(("openpyxl", "h5py"))
        if "preview.py" in modules:
            packages.update(("scipy", "pyFAI", "fabio", "h5py"))
        versions = {}
        for package in sorted(packages):
            try:
                versions[package] = metadata.version(package)
            except metadata.PackageNotFoundError:
                versions[package] = None
        fingerprint = digest({"binding": binding, "code": code, "dependencies": versions})
        receipt = self.root / f"{name}.json"
        if cacheable:
            try:
                saved = json.loads(receipt.read_text(encoding="utf-8"))
                if saved["fingerprint"] == fingerprint and saved["result_sha256"] == digest(saved["result"]):
                    self.state["stages"][name] = {"status": "reused", "fingerprint": fingerprint}
                    self._log(name, "reused")
                    return saved["result"]
            except (OSError, ValueError, KeyError, TypeError):
                pass
        started = time.perf_counter()
        self.state["current_stage"] = name
        self.state["stages"][name] = {"status": "running", "fingerprint": fingerprint}
        write_json(self.output / "status.json", self.state)
        self._log(name, "started")
        try:
            result = json_value(function())
        except Exception:
            self.state["stages"][name] = {"status": "incomplete", "fingerprint": fingerprint}
            self._log(name, "incomplete")
            raise
        if cacheable:
            write_json(receipt, {"fingerprint": fingerprint, "result_sha256": digest(result), "result": result})
        self.state["stages"][name] = {"status": "computed", "fingerprint": fingerprint, "elapsed_s": time.perf_counter() - started,
                                      "cacheable": cacheable}
        self._log(name, "computed")
        return result

    def _log(self, name, status):
        with (self.output / "run.log").open("a", encoding="utf-8") as stream:
            stream.write(f"{name}: {status}\n")


def _alive(pid):
    if type(pid) is not int or pid <= 0 or pid > 0xFFFFFFFF:
        return False
    if os.name == "nt":
        import ctypes
        from ctypes import wintypes

        kernel = ctypes.WinDLL("kernel32", use_last_error=True)
        kernel.OpenProcess.argtypes = [wintypes.DWORD, wintypes.BOOL, wintypes.DWORD]
        kernel.OpenProcess.restype = wintypes.HANDLE
        kernel.GetExitCodeProcess.argtypes = [wintypes.HANDLE, ctypes.POINTER(wintypes.DWORD)]
        kernel.GetExitCodeProcess.restype = wintypes.BOOL
        kernel.CloseHandle.argtypes = [wintypes.HANDLE]
        kernel.CloseHandle.restype = wintypes.BOOL

        ctypes.set_last_error(0)
        handle = kernel.OpenProcess(0x1000, False, pid)
        if not handle:
            return ctypes.get_last_error() == 5
        try:
            code = wintypes.DWORD()
            return not kernel.GetExitCodeProcess(handle, ctypes.byref(code)) or code.value == 259
        finally:
            kernel.CloseHandle(handle)
    try:
        os.kill(pid, 0)
        return True
    except ProcessLookupError:
        return False
    except PermissionError:
        return True


def _reserve_writer_marker(path):
    """Keep older PID-file writers out; the caller already owns the OS lock."""
    for _ in range(2):
        try:
            path.mkdir()
            return
        except FileExistsError:
            if path.is_dir():
                # An empty marker from an interrupted current writer is safe to reuse.
                if path.is_symlink() or any(path.iterdir()):
                    raise InputError("Cannot verify the existing output lock directory", "output_locked") from None
                return
            try:
                owner = json.loads(path.read_text(encoding="utf-8"))
                pid = owner["pid"]
                if type(pid) is not int or pid <= 0:
                    raise ValueError("Invalid lock owner PID")
            except FileNotFoundError:
                continue
            except (ValueError, TypeError, KeyError, OSError) as exc:
                raise InputError("Cannot verify the existing output lock", "output_locked") from exc
            if _alive(pid):
                raise InputError("Another process owns this result directory", "output_locked", pid=pid) from None
            try:
                path.unlink()
            except FileNotFoundError:
                pass
    raise InputError("Result directory lock changed during acquisition", "output_locked")


@contextmanager
def output_lock(output):
    """Serialize recovery and delivery on a stable file, also across process exit."""
    output = Path(output)
    lockfile = output / ".insitulink" / "writer.lock"
    lockfile.parent.mkdir(parents=True, exist_ok=True)
    # Keep the inode between runs. Closing the handle releases ownership, even
    # on a crash; unlinking it could allow two writers to lock different inodes.
    with lockfile.open("a+b") as guard:
        try:
            if os.name == "nt":
                import msvcrt
                guard.seek(0)
                msvcrt.locking(guard.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl
                fcntl.flock(guard, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as exc:
            raise InputError(f"Cannot acquire exclusive access to the result directory: {exc}", "output_locked") from exc
        marker = output / ".insitulink.lock"
        _reserve_writer_marker(marker)
        try:
            yield
        finally:
            try:
                marker.rmdir()
            except FileNotFoundError:
                pass
