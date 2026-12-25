"""A worker that never responds must not prevent deadline cleanup."""

import json
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]


@pytest.mark.parametrize("ignore_term", [False, True])
def test_deadline_unblocks_readers_and_reaps_worker(tmp_path, ignore_term):
    worker = tmp_path / "blocked.js"
    worker.write_text(
        ('process.on("SIGTERM",()=>{});\n' if ignore_term else "")
        + "process.stdin.resume();setInterval(()=>{},1000);\n"
        + 'require("fs").writeFileSync(process.argv[1]+".ready","");\n'
    )
    script = r"""
import json, signal, sys, time
from contextlib import ExitStack
from pathlib import Path
from pokemon import p21
p21.WORKER = Path(sys.argv[1])
def expired(*_):
    raise TimeoutError("fixture deadline")
signal.signal(signal.SIGALRM, expired)
try:
    with ExitStack() as stack:
        workers = p21.Workers(stack, Path("/tmp"), Path(sys.argv[2]), 1)
        # Start the deadline once the signal handler exists, however slowly node starts.
        while not Path(sys.argv[1] + ".ready").exists():
            time.sleep(0.01)
        started = time.monotonic()
        signal.setitimer(signal.ITIMER_REAL, 0.5)
        workers.play("base", [(0, {})], [])
except TimeoutError:
    pass
else:
    raise AssertionError("Worker unexpectedly replied")
finally:
    signal.setitimer(signal.ITIMER_REAL, 0)
assert all(p.poll() is not None for p in workers.workers)
print(json.dumps(dict(seconds=time.monotonic()-started, codes=[p.returncode for p in workers.workers])))
"""
    try:
        result = subprocess.run(
            [sys.executable, "-B", "-c", script, str(worker), str(tmp_path)],
            cwd=ROOT,
            capture_output=True,
            text=True,
            timeout=60,  # a blocked reader never returns; a busy machine only starts slowly
            check=True,
        )
    finally:
        # If the script itself times out, its worker would outlive it. The path is unique.
        subprocess.run(["pkill", "-9", "-f", str(worker)], check=False)
    data = json.loads(result.stdout)
    assert data["seconds"] < 20
    assert data["codes"] == ([-9] if ignore_term else [-15])
