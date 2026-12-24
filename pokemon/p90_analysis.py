"""Analyze P90 and P91 from their recorded streaks and replays."""

import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np

from pokemon.emerald_streak import fixed_iv
from pokemon.p91 import LISTS, SEEDS
from pokemon.tower_review import spearman

DRAWS = 10_000


def interval(draws, digits=2):
    return [round(float(q), digits) for q in np.quantile(draws, [0.025, 0.975])]


def contrast(new, old, seed=90):
    """Gap between two sets of teams on shared lists, resampling teams and lists."""
    a, b = np.asarray(new, float), np.asarray(old, float)
    rng = np.random.default_rng(seed)
    draws = []
    for _ in range(DRAWS):
        lists = rng.integers(0, a.shape[1], a.shape[1])
        x = a[rng.integers(0, len(a), len(a))][:, lists].mean()
        draws.append(x - b[rng.integers(0, len(b), len(b))][:, lists].mean())
    return dict(mean=round(float(a.mean() - b.mean()), 2), interval=interval(draws))


def key(entry):
    return tuple(sorted(m["species"] for m in entry["team"]))


def p90(raw):
    sets = raw["sets"]
    wins = {k: np.array([e["test"] for e in v], float) for k, v in sets.items()}
    out = dict(
        games=raw["games"],
        caps=raw["caps"],
        seconds=raw["seconds"],
        revision=raw["revision"],
        means={k: round(float(v.mean()), 2) for k, v in wins.items()},
        silver={k: round(float((v >= 35).mean()), 3) for k, v in wins.items()},
        gold={k: int((v >= 70).sum()) for k, v in wins.items()},
        primary=contrast(wins["model"], wins["finalists"]),
        model_minus_anchor=contrast(wins["model"], wins["anchor"]),
        anchor_minus_finalists=contrast(wins["anchor"], wins["finalists"]),
        both_names={
            k: sum({"Latios", "Metagross"} <= set(key(e)) for e in v) for k, v in sets.items()
        },
        model_minus_finalists_with_both=contrast(
            wins["model"],
            wins["finalists"][[{"Latios", "Metagross"} <= set(key(e)) for e in sets["finalists"]]],
        ),
        shared_trios=len({key(e) for e in sets["model"]} & {key(e) for e in sets["finalists"]}),
    )
    rand = sets["random"]
    truth = wins["random"].mean(1)
    model, own = (np.array([e[k] for e in rand]) for k in ("predicted", "own"))
    rng = np.random.default_rng(90)
    draws = []
    for _ in range(DRAWS):
        k = rng.integers(0, len(rand), len(rand))
        draws.append(spearman(model[k], truth[k]) - spearman(own[k], truth[k]))
    out["ranking"] = dict(
        model=round(spearman(model, truth), 2),
        own=round(spearman(own, truth), 2),
        gain_interval=interval(draws),
        split_half=round(
            spearman(wins["random"][:, ::2].mean(1), wins["random"][:, 1::2].mean(1)), 2
        ),
    )
    out["top"] = {
        k: [
            dict(team=[m["species"] for m in sets[k][i]["team"]], mean=round(float(v), 2))
            for i, v in sorted(enumerate(wins[k].mean(1)), key=lambda r: -r[1])[:5]
        ]
        for k in ("model", "finalists", "anchor")
    }
    return out


def survival(p):
    """Expected streak and chance of 70 for lists of win chances, averaged over lists.

    Battles use independent seeds, so a product of estimated chances is unbiased.
    """
    alive = np.cumprod(p, axis=-1)
    return float(alive.sum(-1).mean()), float(alive[..., -1].mean())


def tier(trainer):
    return "Anabel" if trainer >= 300 else str(fixed_iv(trainer))


def matchups(raw):
    k = len(raw["teams"])
    wins = np.array([[int(c) for c in w] for w in raw["wins"]]).reshape(k, LISTS, 70, SEEDS)
    first, second = (wins[..., s].mean(-1) for s in (slice(0, 16), slice(16, 32)))
    tiers = np.array([tier(t) for t, _ in raw["opponents"]]).reshape(LISTS, 70)
    out = []
    for i, team in enumerate(raw["teams"]):
        p = wins[i].mean(-1)
        streak, gold = survival(p)
        order = np.argsort(first[i].ravel(), kind="stable")[: LISTS * 7]
        hard = np.zeros(LISTS * 70, bool)
        hard[order] = True
        hard = hard.reshape(LISTS, 70)
        loss = 1 - second[i]
        fixed = np.where(hard, 1.0, second[i])
        bins = {}
        for name, low, high in (
            ("under half", -1, 0.5),
            ("half to 0.9", 0.5, 0.9),
            ("0.9 and up", 0.9, 2),
        ):
            m = (first[i] >= low) & (first[i] < high)
            bins[name] = dict(
                battles=round(float(m.mean()), 3),
                losses=round(float(loss[m].sum() / loss.sum()), 3),
            )
        rows = raw["faints"][i * LISTS * 70 : (i + 1) * LISTS * 70]
        faints, seen = Counter(), Counter()
        for r, (_, rivals) in zip(rows, raw["opponents"], strict=True):
            faints.update(r)
            seen.update(rivals)
        total = sum(faints.values())
        out.append(
            dict(
                set=team["set"],
                team=[m["species"] for m in team["team"]],
                streak=round(streak, 2),
                chance70=gold,
                loss_rate=round(float(1 - p.mean()), 4),
                blocks=[round(float(1 - p[:, b : b + 7].mean()), 3) for b in range(0, 70, 7)],
                tiers={
                    t: round(float(1 - p[tiers == t].mean()), 3)
                    for t in sorted(set(tiers.ravel()), key=lambda t: (t == "Anabel", len(t), t))
                },
                hardest_tenth=dict(
                    losses=round(float(loss[hard].sum() / loss.sum()), 3),
                    streak_now=round(survival(second[i])[0], 2),
                    streak_if_won=round(survival(fixed)[0], 2),
                    chance70_if_won=survival(fixed)[1],
                ),
                bins=bins,
                killers=[
                    dict(species=s, share=round(n / total, 3), battles=seen[s])
                    for s, n in faints.most_common(10)
                ],
            )
        )
    return out


def kind(change):
    a, b = (c.split()[0] for c in (change["usual"], change["chosen"]))
    return f"{a} to {b}"


def decisions(raw):
    wins = np.array([[int(c) for c in w] for w in raw["wins"]]).reshape(-1, LISTS * 70, SEEDS)
    rows = []
    for j in range(0, len(raw["plays"]), 3):
        plays = raw["plays"][j : j + 3]
        a = plays[0]
        if any((p["team"], p["battle"]) != (a["team"], a["battle"]) for p in plays):
            raise ValueError("Plays out of order")
        usual = 1 - wins[a["team"], a["battle"], SEEDS // 2 :].mean()
        better = 1 - np.mean([p["win"] for p in plays])
        rows.append((a["team"], 1 / a["chance"], usual, better))
    team, weight, usual, better = map(np.array, zip(*rows, strict=True))

    def removed(k):
        return 1 - (weight[k] * better[k]).sum() / (weight[k] * usual[k]).sum()

    rng = np.random.default_rng(91)
    groups = [np.flatnonzero(team == t) for t in sorted(set(team))]
    draws = [removed(np.concatenate([rng.choice(g, len(g)) for g in groups])) for _ in range(DRAWS)]
    changes = [c for p in raw["plays"] for c in p["changes"]]
    total = sum(p["decisions"] for p in raw["plays"])
    kinds = {}
    for name in sorted({kind(c) for c in changes}):
        fresh = [c["fresh"] for c in changes if kind(c) == name]
        kinds[name] = dict(
            count=len(fresh),
            fresh=round(float(np.mean(fresh)), 3),
            share=round(sum(fresh) / sum(c["fresh"] for c in changes), 3),
        )
    return dict(
        battles=len(rows),
        plays=len(raw["plays"]),
        games=sum(p["games"] for p in raw["plays"]),
        removed=round(float(removed(np.arange(len(rows)))), 3),
        interval=interval(draws, 3),
        by_team=[round(float(removed(g)), 3) for g in groups],
        sampled_loss=dict(
            usual=round(float(usual.mean()), 3), rollout=round(float(better.mean()), 3)
        ),
        decisions=total,
        changed=len(changes),
        first=round(float(np.mean([c["first"] for c in changes])), 3),
        fresh=round(float(np.mean([c["fresh"] for c in changes])), 3),
        kinds=kinds,
        turn1=dict(
            count=sum(c["turn"] == 1 for c in changes),
            share=round(
                sum(c["fresh"] for c in changes if c["turn"] == 1)
                / sum(c["fresh"] for c in changes),
                3,
            ),
        ),
        stay_in={
            s: sum(kind(c) == "move to switch" and c["active"] == s for c in changes)
            for s in sorted({c["active"] for c in changes})
        },
    )


def report(raw90, raw91):
    return dict(
        p90=p90(raw90),
        p91=dict(
            revision=raw91["revision"],
            seconds=[raw91["seconds_a"], raw91["seconds_b"]],
            caps=raw91["caps"],
            matchups=matchups(raw91),
            decisions=decisions(raw91),
        ),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("p90", type=Path)
    parser.add_argument("p91", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    raw = [json.loads(p.read_bytes()) for p in (args.p90, args.p91)]
    args.out.write_text(json.dumps(report(*raw), indent=2) + "\n")
