"""Plays a network against many rivals at once on rented machines, and brings the results home.

python -m pokemon.ou.rivals.launch --most DOLLARS OUT DATASET TEAMS NET BLOCKS PAIRS WORKERS RIVAL,RIVAL.. [RIVAL,RIVAL.. ...]

One machine for each group of rivals, and for each part of BLOCKS: 0,1/2,3 gives every group two machines. DATASET is a private
Hugging Face dataset. TEAMS and NET are paths in it, but NET may also be a rival, so that two of them meet. Only committed files are
sent, to DATASET/code/COMMIT, so every result names the code that made it. --most is what it may cost if every job runs until
its time limit. Each finished job leaves a log in OUT. OUT/jobs.txt has the ids: `hf jobs cancel ID` stops one.
"""

import json
import math
import re
import subprocess
import sys
import tarfile
import tempfile
import time
from io import BytesIO
from pathlib import Path

from pokemon.ou.rivals import names

ROOT = Path(__file__).parents[3]
SENT = ["pokemon/__init__.py", "pokemon/ou", "pokemon/outside_player.js", "pokemon/kakuna_server.py", "pokemon/evolve/rulebook.js"]  # fmt: skip
FLAVOR, PRICE, HOURS = "cpu-upgrade", 0.03, 3


def git(*x: str) -> bytes:
    return subprocess.run(["git", "-C", str(ROOT), *x], capture_output=True, check=True).stdout


def hf(*x: str) -> str:
    p = subprocess.run(["uvx", "hf", *x], capture_output=True, text=True, stdin=subprocess.DEVNULL)
    if p.returncode:
        raise RuntimeError(f"hf {x[0]} {x[1]}: {p.stderr[-2000:]}")
    return p.stdout


def send(dataset: str) -> str:
    commit = git("rev-parse", "--short=10", "HEAD").decode().strip()
    if left := git("status", "--porcelain", "--", *SENT).decode():
        print(f"Not committed, so not sent:\n{left}", end="")
    with tempfile.TemporaryDirectory() as d:
        tarfile.open(fileobj=BytesIO(git("archive", commit, *SENT))).extractall(d, filter="data")
        hf("upload", dataset, d, f"code/{commit}", "--repo-type", "dataset")
    return commit


def main() -> None:
    assert sys.argv[1] == "--most", __doc__
    most, out, dataset = float(sys.argv[2]), Path(sys.argv[3]), sys.argv[4]
    teams, net, blocks, *numbers = sys.argv[5:10]
    groups = [g.split(",") for g in sys.argv[10:]]
    if unknown := {r for g in groups for r in g} - set(names()):
        sys.exit(f"Not in rivals.json: {sorted(unknown)}")
    jobs = [(g, b) for g in groups for b in blocks.split("/")]
    cost = len(jobs) * PRICE * HOURS
    print(f"{len(jobs)} machines, at most ${cost:.2f}", flush=True)
    if cost > most:
        sys.exit("More than --most")
    one = net if net in names() else f"/data/{net}"
    commit = send(dataset)
    out.mkdir(parents=True, exist_ok=True)
    left = {}
    for g, b in jobs:
        code = f"/data/code/{commit}"
        said = hf(
            "jobs", "run", "--detach", "--flavor", FLAVOR, "--timeout", f"{HOURS}h", "--name", f"rivals-{g[0].lower().replace('_', '-').replace('.', '-')}",
            "-v", f"hf://datasets/{dataset}:/data:ro", "rust:1-trixie",
            "bash", f"{code}/pokemon/ou/rivals/job.sh", code, f"/data/{teams}", one, b, *numbers, *g,
        )  # fmt: skip
        found = re.search(r"\bid=([0-9a-f]{20,})", said)
        assert found, said
        left[found[1]] = f"{net + '-' if net in names() else ''}{g[0]}-{b.replace(',', '-')}"
        with (out / "jobs.txt").open("a") as f:
            f.write(f"{found[1]} {commit} {','.join(g)} {b}\n")
    while left:
        time.sleep(45)
        try:
            running = hf("jobs", "ps")
        except RuntimeError:
            continue
        if not running.startswith(("job_id", "No results found")):
            continue
        for job in [j for j in left if j not in running]:
            (out / f"{left[job]}.log").write_text(hf("jobs", "logs", job))
            for line in (out / f"{left[job]}.log").read_text().splitlines():
                if line.startswith(("FAILED", '{"net"')):
                    print(line[:300], flush=True)
            del left[job]
    print("all done")


def results(folders: list[str]) -> list[list]:
    """The finished matches in some OUT folders, as pokemon.ou.rate reads them. Parts of one match are added up."""
    parts: dict[tuple, list[dict]] = {}
    for f in sorted(x for d in folders for x in Path(d).glob("*.log")):
        for line in f.read_text().splitlines():
            if line.startswith('{"net"'):
                r = json.loads(line)
                parts.setdefault((r["net"], r["rival"]), []).append(r)
    rows = []
    for who, some in parts.items():
        games = sum(r["games"] for r in some)
        score = sum(r["games"] * r["score"] for r in some) / games
        # The parts are different battles, so their errors add up as squares.
        low, high = (
            math.hypot(*(r["games"] * (r["score"] - r[end]) for r in some)) / games
            for end in ("low", "high")
        )
        rows.append([*who, round(score, 4), round(score - low, 4), round(score + high, 4)])
    return rows


if __name__ == "__main__":
    if sys.argv[1] == "results":
        print(json.dumps(results(sys.argv[2:]), indent=0))
    else:
        main()
