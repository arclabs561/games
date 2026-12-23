"""Join immutable search, rule replay, opening and ladder summaries for the gallery."""

import json
from math import comb
from pathlib import Path

import numpy as np

from pokemon.scale_audit import verify

HERE = Path(__file__).parent


def ranks(rows):
    """Condition on a focal team and sample eight of its sixteen rivals."""
    entrants = [r for r in rows if r["policy"] == "original"]
    scores = np.array([r["lengths"] for r in entrants])
    verify(scores.shape == (17, 64), "rank panel")
    draws = np.random.default_rng(0).integers(64, size=(5000, 64))
    means = scores[:, draws].sum(axis=2)
    observed = scores.sum(axis=1)
    result = []
    for i, r in enumerate(entrants):
        above = int((observed > observed[i]).sum())
        samples = 1 + (means > means[i]).sum(axis=0)
        result.append(
            dict(
                team=[m["species"] for m in r["team"]],
                rank=above + 1,
                subsets=[comb(above, k) * comb(16 - above, 8 - k) for k in range(9)],
                schedules=np.bincount(samples, minlength=18)[1:].tolist(),
            )
        )
    return sorted(result, key=lambda r: r["rank"])


def combined():
    def load(tag):
        return json.loads((HERE / "results" / (tag + ".json")).read_bytes())

    data = load("p18")
    data["lead"] = load("p18-lead")
    data.update(
        pairs=load("p18-pairs"), flow=load("p18-flow"), oracle=load("p19"), tower=load("p20")
    )
    for i, (r, f, o) in enumerate(
        zip(data["runs"], data["flow"], data["oracle"]["runs"], strict=True)
    ):
        chosen, base = data["tower"]["rows"][2 * i : 2 * i + 2]
        verify(
            all((r["arm"], r["seed"]) == (x["arm"], x["seed"]) for x in (f, o, chosen, base)),
            "row identity",
        )
        verify(
            f["lineage"][-1]["program"]
            == r["program"]
            == o["request"]["program"]
            == chosen["program"]
            and not base["program"],
            "program drift",
        )
        verify(
            o["request"]["team"] == r["team"]
            and chosen["team"]
            == base["team"]
            == [{k: v for k, v in m.items() if not k.startswith("_")} for m in r["team"]],
            "team drift",
        )
    data["corrections"] = load("p23")["ladder"]
    for old, new in zip(data["tower"]["rows"], data["corrections"]["results"]["rows"], strict=True):
        verify(
            all(old[k] == new[k] for k in ("team", "policy", "arm", "seed", "program")),
            "replay changed team or player",
        )
    data["ranks"] = ranks(data["corrections"]["results"]["rows"])
    return data


def render(root):
    from pokemon.national_review import portraits

    data = combined()
    raw = json.dumps(data, separators=(",", ":")) + "\n"
    data["images"] = portraits(root)
    body = json.dumps(data, separators=(",", ":")).replace("<", r"\u003c")
    return raw, (HERE / "p18.html").read_text().replace("__P18__", body)
