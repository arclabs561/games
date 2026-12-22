"""Build a paired validation report from the immutable P11 battle records."""

import json
from collections import Counter
from pathlib import Path

import numpy as np

from pokemon.overnight import Box
from pokemon.scale_audit import read_step, verify
from pokemon.scale_stats import CONDITIONS, summarize
from pokemon.scale_tree import read_winners
from pokemon.stat_goals import STATS
from pokemon.tower_growth import growth

HERE = Path(__file__).parent


def validate_row(payload, pair, condition, seed):
    row = payload["test"]
    verify((row["seed"], row["condition"]) == (seed, condition), "Incorrect evaluation order")
    team = pair if condition != "damage" else [[*t[:3], "damage"] for t in pair]
    (batch,) = payload["batches"]
    verify(batch["label"] == "P11-fresh" and batch["teams"] == team, "Unmatched finalist")
    verify(
        batch["block"] == (-1 if condition in ("selected", "damage") else 100 + int(condition[-1])),
        "Wrong IV block",
    )
    verify([i + 64 for i in row["panel"]] == batch["opponents"], "Unmatched archive")
    caps = []
    for wins, results in zip(row["wins"], batch["results"], strict=True):
        verify(
            len(wins) == 4900
            and all(
                w == b[0] == int(b[2] == ("p1" if i % 4 < 2 else "p2")) and not (b[1] and b[2])
                for i, (w, b) in enumerate(zip(wins, results, strict=True))
            ),
            "Outcome mismatch",
        )
        caps.append(sum(b[1] for b in results))
    return row, caps


def matchup_rows(panel, opponents, wins, cap):
    keys = [tuple(sorted(m[0] for m in t[:3])) for t in opponents]
    output = []
    for trio, draws in Counter(keys[i] for i in panel).most_common():
        mask = np.array([keys[i] == trio for i in panel])
        pairs = wins[:, :, mask]
        output.append(
            dict(
                names=trio,
                draws=draws,
                builds=keys.count(trio),
                wins=pairs.sum(axis=2).tolist(),
                caps=cap[:, :, mask].sum(axis=2).tolist(),
                split=np.bincount(
                    (pairs[:, 0, :] * 2 + pairs[:, 1, :]).ravel(), minlength=4
                ).tolist(),
            )
        )
    return output


def report(base, root):
    run = base / "scale-run"

    def load(path):
        return json.loads((run / path).read_bytes())

    result = load("results.json")
    verify(
        load("progress.json")["status"] == "completed"
        and not result["fixture"]
        and result["seeds"] == list(range(1, 21))
        and result["games"] == 159132000,
        "Incomplete P11 results",
    )
    opponents = load("manifest.json")["config"]["pool"]["test"]
    finalists = load("finalists.json")
    verify(finalists == result["finalists"], "Roster changed")
    winners = read_winners(run, 20000)
    journal = [r for r in winners if r["generation"] == 1000]

    def trio(r):
        return tuple(sorted(g[0] for g in r["champion"][:3]))

    counts = Counter(map(trio, winners))
    frozen = Counter(map(trio, journal))
    verify(
        [r["champion"] for r in journal] == [team for pair in finalists for team in pair],
        "Wrong champion",
    )
    rows = []
    caps = []
    selected_caps = []
    for s, pair in enumerate(finalists, 1):
        for condition in CONDITIONS:
            payload = read_step(run / "checkpoints", 20001 + len(rows))
            row, count = validate_row(payload, pair, condition, s)
            rows.append(row)
            caps.append(count)
            if condition == "selected":
                selected_caps.append(
                    [[int(b[1]) for b in a] for a in payload["batches"][0]["results"]]
                )
    check = summarize(rows, opponents)
    verify(all(result[k] == v for k, v in check.items()), "Recount differs from results")
    wins = np.array([r["wins"] for r in rows if r["condition"] == "selected"])
    matchups = matchup_rows(rows[0]["panel"], opponents, wins, np.array(selected_caps))
    box = Box(root, True)

    def member(gene, block):
        mon, stats = box.materialize(gene, block)
        return dict(
            name=gene[0],
            item=mon["item"],
            moves=mon["moves"],
            ability=mon["ability"],
            nature=mon["nature"],
            iv=[mon["ivs"][k] for k in STATS],
            ev=[mon["evs"][k] for k in STATS],
            stats=[stats[k] for k in STATS],
        )

    builds = [
        [[[member(g, block) for g in team[:3]] for team in pair] for pair in finalists]
        for block in [-1, *range(100, 105)]
    ]
    return dict(
        results=result,
        trios=[(names, n, frozen[names]) for names, n in counts.most_common()],
        catalog=box.names,
        matchups=matchups,
        builds=builds,
        selection=[r["wins"] for r in journal],
        caps=np.array(caps).reshape(20, 7, 2).tolist(),
        growth=growth(base, 20000),
    )
