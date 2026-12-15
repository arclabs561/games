"""Replay C13's archived calls, preserving the original pairing and bootstrap.

python -m codenames.c13_replay --archive-repo /path/to/games --logs /path/to/runs/c13

Only aggregate scores and input digests are written. Logs remain outside the repo.
The primary calculation follows c13.py at the pinned archive commit below.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
from collections import Counter
from pathlib import Path

import numpy as np

from codenames import c4, c11, legality
from codenames.c4score import holm, rounded

COMMIT = "6f5ace48aa29b4c693fdc3e281714b0f497480ec"
MODELS = ("gpt-oss-120b", "llama-3.3-70b")
GIVERS = ("potion", "Qwen3-Embedding-0.6B")
SEEDS = (1, 2, 3, 4, 5)
TEST, N = 13004, 400
OUT = Path(__file__).with_name("results") / "c13-replay.json"
CALL_SHA256 = {
    "gpt-oss-120b": "a61a81a59123ed3e6912e0224deac0e48a977387e4e845479a902ef4ba1e0241",
    "llama-3.3-70b": "5e1ff0e6f1b8a67fc3ca50997bc6741e76f7d52071fb8df87cbdfd194ae3799d",
}


def digest(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def arms() -> list[str]:
    return [
        a
        for g in GIVERS
        for a in [f"{g}|start", f"{g}|count1"]
        + [f"{g}|{kind}|{seed}" for kind in ("self", "population") for seed in SEEDS]
    ]


def archive(repo: Path, name: str) -> bytes:
    return subprocess.check_output(
        ["git", "-C", str(repo), "show", f"{COMMIT}:codenames/results/{name}"]
    )


def replay_cell(board, count: int, record: dict | None, historical: str) -> tuple[str, bool]:
    """Authenticate the old cell using the final reply, then score its named prefix."""
    status = c11.status_of(record, board.unrevealed())
    if status not in c11.ANSWERED:
        if historical != f"-{status}":
            raise ValueError("Logged failure differs from the historical cell")
        return historical, False
    if record is None:
        raise ValueError("An answered cell needs a record")
    ranked = c4.read_ranking(record["reply"], board.unrevealed())
    padded = c4.play_turn(board, ranked["ranking"], count)
    if c11.read_cell(historical) != (*padded, status == "cut"):
        raise ValueError("Logged padded score differs from the historical cell")
    corrected = c11.cell(board, count, record)
    return corrected, corrected != historical


def primary(values: dict, keep: np.ndarray, resamples: int = 10_000) -> dict:
    """Original shared board bootstrap with paired training seeds within each giver."""
    idx = np.flatnonzero(keep)
    n = len(idx)
    if n < 2:
        raise ValueError("At least two complete boards are required")

    def mean_models(arm):
        return np.mean([values[arm, m] for m in MODELS], axis=0)[idx]

    groups = []
    for giver in GIVERS:
        pop = np.stack([mean_models(f"{giver}|population|{s}") for s in SEEDS])
        slf = np.stack([mean_models(f"{giver}|self|{s}") for s in SEEDS])
        groups.append((pop, slf, mean_models(f"{giver}|count1")))
    differences = {
        "h_self": np.mean([p.mean(axis=0) - s.mean(axis=0) for p, s, _ in groups], axis=0),
        "h_rule": np.mean([p.mean(axis=0) - c for p, _, c in groups], axis=0),
    }
    reps = {h: np.empty(resamples) for h in differences}
    rng = np.random.default_rng(0)
    for r in range(resamples):
        b = rng.integers(0, n, n)
        hs, hr = [], []
        for pop, slf, c1 in groups:
            s = rng.integers(0, len(SEEDS), len(SEEDS))
            p = pop[s][:, b].mean()
            hs.append(p - slf[s][:, b].mean())
            hr.append(p - c1[b].mean())
        reps["h_self"][r], reps["h_rule"][r] = np.mean(hs), np.mean(hr)
    result = {}
    p_values: dict[str, float] = {}
    for h, d in differences.items():
        lo, hi = np.percentile(reps[h], [2.5, 97.5])
        mean = float(d.mean())
        wrong = np.mean(reps[h] <= 0) if mean > 0 else np.mean(reps[h] >= 0)
        p_values[h] = min(1.0, 2 * float(wrong))
        sd = float(np.std(d, ddof=1))
        result[h] = {
            "mean": mean,
            "ci": [float(lo), float(hi)],
            "p": p_values[h],
            "n": n,
            "sd": sd,
            "mde_at_0.05": 2.80 * sd / np.sqrt(n),
            "mde_at_holm": 3.08 * sd / np.sqrt(n),
        }
        if h == "h_rule":
            result[h]["inside_margin"] = bool(-0.10 < lo < hi < 0.10)
    reject = holm(p_values)
    for h in result:
        result[h]["holm_rejects"] = bool(reject[h])
    return rounded(result, 4)


def replay(repo: Path, logs: Path) -> dict:
    picks = archive(repo, "c13-picks.txt")
    published = json.loads(archive(repo, "c13.json"))
    runs = json.loads(archive(repo, "c13-runs.json"))
    pins = {r["run"]: r["guesses_sha256"] for r in runs["jobs"] if "guesses_sha256" in r}
    targets = c11.targets(picks.decode(), TEST, range(N), arms())
    old, new, counts, hashes = {}, {}, {}, {}
    for model in MODELS:
        folder = logs / f"test-{model}"
        guesses = (folder / "guesses.txt").read_bytes()
        if digest(guesses) != pins[f"test-{model}"]:
            raise ValueError("Historical guesses digest differs from the pinned run")
        historical = c11.read_guesses(guesses.decode())
        raw = (folder / f"calls-{model}.jsonl").read_bytes()
        if digest(raw) != CALL_SHA256[model]:
            raise ValueError("Call log digest differs from the recovered archive")
        final = {}
        calls = Counter()
        boards_by_key = {k: b for rows in targets.values() for k, b in rows}
        for line in raw.decode().splitlines():
            record = json.loads(line)
            tag = record["tag"]
            if tag["part"] != "guess" or tag["seed"] != TEST:
                raise ValueError("Unexpected partition in the call log")
            key = (tag["seed"], tag["board"], tag["clue"], tag["count"])
            if key not in boards_by_key:
                raise ValueError("Unrequested prompt in the call log")
            if (
                key in final
                and c11.status_of(final[key], boards_by_key[key].unrevealed()) not in c11.RESENT
            ):
                raise ValueError("An answered prompt was unexpectedly retried")
            final[key] = record
            calls[key] += 1
        expected = {k for rows in targets.values() for k, _ in rows}
        if set(final) != expected or any(n not in (1, 2) for n in calls.values()):
            raise ValueError("Missing, extra or over-retried prompts")
        stats = Counter(calls=len(raw.splitlines()), distinct_prompts=len(final))
        stats["retried_prompts"] = sum(n == 2 for n in calls.values())
        for arm, rows in targets.items():
            prior = historical[arm, model, TEST, 0]
            if len(prior) != N:
                raise ValueError("Wrong number of historical board scores")
            corrected = []
            for (key, board), previous in zip(rows, prior, strict=True):
                current, changed = replay_cell(board, key[3], final[key], previous)
                corrected.append(current)
                stats["arm_cells"] += 1
                stats["changed_arm_cells"] += changed
            old[arm, model] = c11.column(prior)
            new[arm, model] = c11.column(corrected)
        counts[model] = dict(stats)
        hashes[model] = {"calls_sha256": digest(raw), "guesses_sha256": digest(guesses)}
    keep = ~np.isnan(np.stack(list(old.values()))).any(axis=0)
    corrected_keep = ~np.isnan(np.stack(list(new.values()))).any(axis=0)
    if not np.array_equal(keep, corrected_keep) or int(keep.sum()) != published["boards_kept"]:
        raise ValueError("The complete-board cohort changed")
    original = primary(old, keep)
    if original != published["primary"]:
        raise ValueError("The original primary bootstrap does not reproduce")
    lists = archive(repo, "c13-lists.json")
    rows = [r for r in json.loads(lists)["boards"] if r["seed"] == TEST]
    if [r["board"] for r in rows] != list(range(N)):
        raise ValueError("Held-out scores do not match the test boards")
    held = {
        (arm, model): np.array([r["values"][arm]["held_out"] for r in rows])
        for arm in arms()
        for model in MODELS
    }
    interaction = {key: new[key] - held[key] for key in new}

    def exploratory(values, mask):
        # The original bootstrap is reused, but no new hypothesis tests are claimed.
        return {
            h: {k: result[k] for k in ("mean", "ci", "n")}
            for h, result in primary(values, mask).items()
        }

    if not (legality.fetching.CACHE / "wordnet-morphology" / ".source.zip").is_file():
        raise ValueError("Strict legality requires the cached WordNet archive; no download allowed")
    strict = keep.copy()
    for rows_for_arm in targets.values():
        for i, (key, board) in enumerate(rows_for_arm):
            if strict[i]:
                strict[i] = legality.strict_legal(key[2], board.unrevealed())
    return {
        "archive_commit": COMMIT,
        "test_seed": TEST,
        "boards_total": N,
        "boards_kept": int(keep.sum()),
        "boards_dropped": int((~keep).sum()),
        "picks_sha256": digest(picks),
        "lists_sha256": digest(lists),
        "inputs": hashes,
        "counts": counts,
        "historical_primary": original,
        "corrected_primary": primary(new, keep),
        "exploratory_matched": {
            "held_out": exploratory(held, keep),
            "lm_minus_held_out": exploratory(interaction, keep),
            "interpretation": "Paired scorer interaction on the same complete boards and training seeds",
        },
        "strict_legal_secondary": {
            "boards_kept": int(strict.sum()),
            "criterion": "All 24 arms pass current strict_legal; subset of the complete-board cohort",
            "corrected": exploratory(new, strict) if strict.sum() >= 2 else None,
        },
        "bootstrap": "10000, seed 0; shared boards and paired training seeds within giver",
        "margin_h_rule": 0.10,
        "scope": "Original clue filter and fixed guessers; scoring correction on the original cohort",
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive-repo", type=Path, required=True)
    parser.add_argument("--logs", type=Path, required=True)
    parser.add_argument("--out", type=Path, default=OUT)
    args = parser.parse_args()
    result = replay(args.archive_repo, args.logs)
    args.out.write_text(json.dumps(result, indent=1, sort_keys=True) + "\n")
    print(json.dumps(result["corrected_primary"], indent=1))


if __name__ == "__main__":
    main()
