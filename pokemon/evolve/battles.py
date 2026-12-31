"""The sandboxed workers that play the battles of generated players."""

import json
import os
import subprocess
import threading
import weakref
from pathlib import Path

HERE = Path(__file__).resolve().parent
DEPS = Path(os.environ.get("POKEMON_DEPS", Path.home() / "Data/Pokemon/Simulator"))
# The two games of the earlier studies. A run plays all of `tournament.GAMES`.
TWO_GAMES = ("emerald", "gold")
# Generated code may read the simulator and players, and nothing else of the user's.
PROFILE = """(version 1)(allow default)(deny network*)(deny file-write*)
(allow file-write* (literal "/dev/null"))(deny process-fork)
(deny file-read* (subpath "{home}"))
(allow file-read-metadata)
{allow}"""


def stop(live: list) -> None:
    """Stop the processes still running."""
    for k, process in enumerate(live):
        if process:
            process.kill()
            process.wait()
            live[k] = None


class Workers:
    """A few worker processes that answer requests in any order."""

    def __init__(self, programs: Path, count: int = 3, script: str = "worker.js"):
        node = subprocess.run(
            ["which", "node"], capture_output=True, text=True, check=True
        ).stdout.strip()
        reads = [DEPS, HERE.parent, HERE, programs]
        allow = "\n".join(f'(allow file-read* (subpath "{p.resolve()}"))' for p in reads)
        profile = PROFILE.format(home=Path.home(), allow=allow)
        self.command = [
            "nice",
            "-n",
            "19",
            "sandbox-exec",
            "-p",
            profile,
            node,
            "--disallow-code-generation-from-strings",
            "--max-semi-space-size=64",
            str(HERE / script),
            str(DEPS / "showdown/dist/sim"),
            str(HERE.parent),
        ]
        self.count = count
        # Processor seconds of all replies so far.
        self.cpu = 0.0
        # Processes stay up between asks, so the simulator is loaded and compiled once.
        self.live: list = [None] * count
        # Several threads ask, and two that wrote to one process would get each other's replies.
        self.turn = threading.Lock()
        weakref.finalize(self, stop, self.live)

    def ask(self, requests: list, limit: float = 600) -> list:
        """Reply to every request. A worker that hangs is stopped and its request fails."""
        with self.turn:
            return self.asked(requests, limit)

    def asked(self, requests: list, limit: float) -> list:
        out: list = [None] * len(requests)
        todo = list(range(len(requests)))[::-1]
        lock = threading.Lock()

        def drive(slot):
            process = self.live[slot]
            while True:
                with lock:
                    if not todo:
                        break
                    i = todo.pop()
                if process is None or process.poll() is not None:
                    process = subprocess.Popen(
                        self.command, stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True
                    )
                assert process.stdin and process.stdout
                timer = threading.Timer(limit, process.kill)
                timer.start()
                try:
                    process.stdin.write(json.dumps(requests[i]) + "\n")
                    process.stdin.flush()
                    line = process.stdout.readline()
                except BrokenPipeError:
                    line = ""
                timer.cancel()
                out[i] = (
                    json.loads(line) if line else {"error": "Worker stopped or ran out of time"}
                )
                if not line:
                    process.kill()
                    process = None
            self.live[slot] = process

        threads = [threading.Thread(target=drive, args=(n,)) for n in range(self.count)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        self.cpu += sum(x.get("cpu", 0) for x in out)
        return out
