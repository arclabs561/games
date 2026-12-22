"""Run the two preregistered local pilots in order after a completed P11."""

import argparse
import json
import os
import shutil
import socket
import subprocess
import sys
import time
from pathlib import Path

from pokemon.overnight import HERE, atomic, revision
from pokemon.p12_run import CAP as SCREEN
from pokemon.p13_width import CAP as WIDTH
from pokemon.p13_width import source

EXPECTED = 159132000


def load(path):
    return json.loads(path.read_bytes())


def ready(run, now):
    progress = load(run / "progress.json")
    if (run / "STOP").exists() or progress["status"] not in ("running", "completed"):
        raise RuntimeError("P11 stopped")
    if progress["status"] == "completed":
        result = load(run / "results.json")
        if result["fixture"] or result["games"] != EXPECTED or progress["games"] != EXPECTED:
            raise RuntimeError("Incomplete P11")
        return True
    if (
        now - (run / "progress.json").stat().st_mtime > 600
        or now >= load(run / "manifest.json")["config"]["deadline"]
    ):
        raise RuntimeError("P11 stale or deadline reached")
    return False


def run(base, root, sim):
    queue = base / "tower-queue"
    queue.mkdir()
    state = dict(
        start=time.time(),
        host=socket.gethostname(),
        pid=os.getpid(),
        workers=14,
        cost=0,
        revision=revision(HERE),
        source=source(),
        stop=str(queue / "STOP"),
    )

    def record(status, **data):
        state.update(status=status, updated=time.time(), **data)
        atomic(queue / "status.json", state)

    def guard():
        if (
            (queue / "STOP").exists()
            or source() != state["source"]
            or revision(HERE) != state["revision"]
        ):
            raise RuntimeError("Queue stopped or revision changed")
        if shutil.disk_usage(base).free < 15 * 1024**3:
            raise RuntimeError("Storage shortage")

    def launch(module, args):
        guard()
        log = queue / (module + ".log")
        command = [sys.executable, "-B", "-m", "pokemon." + module, *map(str, args)]
        record("running", module=module, command=command, log=str(log))
        with (
            log.open("x") as stream,
            subprocess.Popen(command, stdout=stream, stderr=subprocess.STDOUT) as proc,
        ):
            while proc.poll() is None:
                try:
                    guard()
                except RuntimeError:
                    if module != "p12_diagnostics":
                        folder = Path(args[-1])
                        if folder.is_dir():
                            (folder / "STOP").touch()
                    raise
                time.sleep(5)
            if proc.returncode:
                raise RuntimeError(f"{module} exited with {proc.returncode}")

    try:
        record("waiting")
        while not ready(base / "scale-run", time.time()):
            guard()
            time.sleep(30)
        # P11 publishes completion just before its workers exit.
        time.sleep(30)
        for module, folder, cap in [
            ("p12_run", "p12-run", SCREEN),
            ("p13_width", "p13-run", WIDTH),
        ]:
            out = base / folder
            if out.exists():
                raise RuntimeError("Output exists")
            launch(module, ["--root", root, "--sim", sim, "--workers", "14", "--out", out])
            results = load(out / "results.json")
            if results["logical"] != cap or not 0 < results["simulated"] <= cap:
                raise RuntimeError("Incorrect pilot budget")
            if module == "p12_run":
                launch("p12_diagnostics", ["--run", out, "--out", base / "p12-plots"])
        record("completed")
    except BaseException as exc:
        record("stopped", reason=str(exc))
        raise


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("base", "root", "sim"):
        parser.add_argument("--" + key, type=Path, required=True)
    args = parser.parse_args()
    run(args.base.resolve(), args.root.resolve(), args.sim.resolve())
