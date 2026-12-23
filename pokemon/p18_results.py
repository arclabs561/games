"""Join immutable search, rule replay, opening and ladder summaries for the gallery."""

import json
from pathlib import Path

from pokemon.scale_audit import verify

HERE = Path(__file__).parent


def combined():
    def load(tag):
        return json.loads((HERE / "results" / (tag + ".json")).read_bytes())

    data = load("p18")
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
    return data


def render(root):
    from pokemon.national_review import portraits

    data = combined()
    raw = json.dumps(data, separators=(",", ":")) + "\n"
    data["images"] = portraits(root)
    body = json.dumps(data, separators=(",", ":")).replace("<", r"\u003c")
    return raw, (HERE / "p18.html").read_text().replace("__P18__", body)
