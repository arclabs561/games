import subprocess
import sys
import time

import pytest

from pokemon.p41 import Guard


@pytest.mark.parametrize("trigger", ["stop", "deadline", "cleanup"])
def test_blocked_worker_is_reaped(tmp_path, trigger):
    proc = subprocess.Popen(
        [
            sys.executable,
            "-u",
            "-c",
            "import signal,time; signal.signal(signal.SIGTERM,signal.SIG_IGN); print('ready',flush=True); time.sleep(30)",
        ],
        stdout=subprocess.PIPE,
        text=True,
    )
    assert proc.stdout is not None
    assert proc.stdout.readline().strip() == "ready"
    guard = Guard([proc], tmp_path, seconds=0.15 if trigger == "deadline" else 30)
    start = time.monotonic()
    try:
        if trigger == "stop":
            (tmp_path / "STOP").touch()
        if trigger == "cleanup":
            guard.close()
        else:
            proc.wait(timeout=5)
            with pytest.raises(InterruptedError):
                guard.check()
        assert proc.poll() is not None
        assert time.monotonic() - start < 5
    finally:
        guard.close()
        proc.stdout.close()
