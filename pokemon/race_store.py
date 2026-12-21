"""Durable generation checkpoints. Callers must hold an exclusive writer lock."""

import gzip
import hashlib
import json
import os
import re
import tempfile
from pathlib import Path


def _json(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()


def _sync(directory):
    fd = os.open(directory, os.O_RDONLY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def _write(path, data):
    with path.open("xb") as stream:
        stream.write(data)
        stream.flush()
        os.fsync(stream.fileno())


class Store:
    """Verify every completed generation on reopen; preserve abandoned staging files."""

    def __init__(self, root: Path):
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)
        _sync(self.root.parent)
        self._step = 0
        self._state = None
        entries = sorted(
            int(p.name) for p in self.root.iterdir() if re.fullmatch(r"[0-9]{12}", p.name)
        )
        for expected, step in enumerate(entries, 1):
            if step != expected:
                raise ValueError("Checkpoint sequence has a gap")
            self._state, _ = self.read(step)
            self._step = step
        pointer = self.root / "latest.json"
        if pointer.exists():
            recorded = json.loads(pointer.read_bytes())
            if type(recorded.get("step")) is not int or not 0 < recorded["step"] <= self._step:
                raise ValueError("Invalid latest pointer")
            receipt = self.root / f"{recorded['step']:012}" / "receipt.json"
            if recorded.get("receipt_sha256") != hashlib.sha256(receipt.read_bytes()).hexdigest():
                raise ValueError("Latest pointer receipt mismatch")
        if self._step:
            self._publish(self._step)

    def _publish(self, step):
        receipt = self.root / f"{step:012}" / "receipt.json"
        data = _json(
            dict(step=step, receipt_sha256=hashlib.sha256(receipt.read_bytes()).hexdigest())
        )
        fd, name = tempfile.mkstemp(prefix=".latest-", dir=self.root)
        with os.fdopen(fd, "wb") as stream:
            stream.write(data)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(name, self.root / "latest.json")
        _sync(self.root)

    def read(self, step: int):
        if type(step) is not int or not 1 <= step < 10**12:
            raise ValueError("Step must be a positive integer")
        directory = self.root / f"{step:012}"
        receipt = json.loads((directory / "receipt.json").read_bytes())
        if receipt.get("step") != step or receipt.get("version") != 1:
            raise ValueError("Invalid checkpoint receipt")
        values = []
        for key in ("state", "payload"):
            data = (directory / f"{key}.json.gz").read_bytes()
            if receipt.get(key) != hashlib.sha256(data).hexdigest():
                raise ValueError(f"Checkpoint {key} digest mismatch")
            value = json.loads(gzip.decompress(data))
            if not isinstance(value, dict):
                raise ValueError(f"Checkpoint {key} must be an object")
            values.append(value)
        return tuple(values)

    def latest(self):
        if not self._step:
            return 0, None
        state, _ = self.read(self._step)
        return self._step, state

    def commit(self, step: int, state: dict, payload: dict):
        if type(step) is not int or step != self._step + 1 or step >= 10**12:
            raise ValueError("Commit must be the next contiguous step")
        if not isinstance(state, dict) or not isinstance(payload, dict):
            raise TypeError("State and payload must be dictionaries")
        # Serialize before creating a staging directory.
        blobs = {
            k: gzip.compress(_json(v), mtime=0) for k, v in (("state", state), ("payload", payload))
        }
        directory = self.root / f"{step:012}"
        if directory.exists():
            raise FileExistsError("Reopen the store to recover an existing generation")
        stage = Path(tempfile.mkdtemp(prefix=f".stage-{step:012}-", dir=self.root))
        receipt: dict = dict(version=1, step=step)
        for key, data in blobs.items():
            _write(stage / f"{key}.json.gz", data)
            receipt[key] = hashlib.sha256(data).hexdigest()
        _write(stage / "receipt.json", _json(receipt))
        _sync(stage)
        os.rename(stage, directory)
        _sync(self.root)
        self._publish(step)
        self._step = step
        self._state = None
