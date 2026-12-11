"""Persistent shared spend accounting for Stage 2 model calls."""

import json
import math
import os
import threading
import uuid
from contextlib import contextmanager

if os.name == "nt":
    import msvcrt
else:
    import fcntl
from pathlib import Path


class SpendLimitExceeded(RuntimeError):
    """The next reserved call would exceed the shared hard cap."""


class SpendLedger:
    def __init__(self, path, *, hard_cap=40.0, warn_at=28.0):
        self.path = Path(path)
        self.hard_cap = float(hard_cap)
        self.warn_at = float(warn_at)
        self._lock = threading.RLock()
        self.path.parent.mkdir(parents=True, exist_ok=True)
        if self.path.exists():
            self.data = json.loads(self.path.read_text(encoding="utf-8"))
        else:
            self.data = {"hard_cap": self.hard_cap, "warn_at": self.warn_at,
                         "spent_usd": 0.0, "reservations": []}
            self._write()
        if self.data["hard_cap"] != self.hard_cap or self.data["warn_at"] != self.warn_at:
            raise ValueError("Spend ledger cap settings do not match this run")

    @property
    def spent_usd(self):
        return float(self.data["spent_usd"])

    @property
    def warned(self):
        return self.spent_usd >= self.warn_at

    def _write(self):
        temporary = self.path.with_name(f".{self.path.name}.{os.getpid()}.tmp")
        temporary.write_text(json.dumps(self.data, sort_keys=True) + "\n", encoding="utf-8")
        os.replace(temporary, self.path)

    @contextmanager
    def _process_lock(self):
        lock_path = self.path.with_name(self.path.name + ".lock")
        with lock_path.open("a+") as stream:
            if os.name == "nt":
                stream.seek(0, os.SEEK_END)
                if stream.tell() == 0:
                    stream.write("0")
                    stream.flush()
                stream.seek(0)
                msvcrt.locking(stream.fileno(), msvcrt.LK_LOCK, 1)
                try:
                    if self.path.exists():
                        self.data = json.loads(self.path.read_text(encoding="utf-8"))
                    yield
                finally:
                    stream.seek(0)
                    msvcrt.locking(stream.fileno(), msvcrt.LK_UNLCK, 1)
            else:
                fcntl.flock(stream.fileno(), fcntl.LOCK_EX)
                try:
                    if self.path.exists():
                        self.data = json.loads(self.path.read_text(encoding="utf-8"))
                    yield
                finally:
                    fcntl.flock(stream.fileno(), fcntl.LOCK_UN)

    def reserve(self, estimate):
        with self._lock:
            with self._process_lock():
                if not math.isfinite(estimate) or estimate < 0:
                    raise ValueError("estimate must be finite and nonnegative")
                if self.spent_usd + estimate > self.hard_cap:
                    raise SpendLimitExceeded("shared spend ledger hard cap reached")
                token = str(uuid.uuid4())
                self.data["reservations"].append({"id": token, "estimate_usd": estimate,
                                                  "settled_usd": None})
                self.data["spent_usd"] += estimate
                self._write()
                return token

    def settle(self, token, actual):
        with self._lock:
            with self._process_lock():
                if not math.isfinite(actual) or actual < 0:
                    raise ValueError("actual must be finite and nonnegative")
                for reservation in self.data["reservations"]:
                    if reservation["id"] == token:
                        if reservation["settled_usd"] is not None:
                            return
                        self.data["spent_usd"] += actual - reservation["estimate_usd"]
                        reservation["settled_usd"] = actual
                        self._write()
                        return
                raise KeyError(token)
