"""Trace guide entries to the complete P80 results and check both print layouts."""

import io
import json
import re
from fractions import Fraction
from math import prod
from pathlib import Path

import pytest
import typst
from PIL import Image

from pokemon import reader
from pokemon import trio_guide as guide
from pokemon.emerald_streak import Streak
from pokemon.move_metadata import metadata
from pokemon.national_review import portraits
from tests.frontier_paths import EMERALD_ROOT


def test_ranks_keep_order_and_measured_setups():
    d = guide.field()
    a = json.loads((guide.RESULTS / "p80.json").read_bytes())
    assert d["n"] == 1024
    assert len(d["teams"]) == len(a["scores"]) == 129
    top = guide.leaders(d)
    assert len(top) == 50
    assert sum(r["pair"] for r in top) == 49
    assert len({r["note"] for r in top}) == 50
    for t in d["teams"]:
        i = t["index"]
        assert len(a["scores"][i]) == d["n"]
        assert sum(a["scores"][i]) == t["total"]
        assert t["rank"] == 1 + sum(sum(scores) > t["total"] for scores in a["scores"])
        assert t["srank"] == 1 + sum(u["silver"] > t["silver"] for u in d["teams"])
        assert t["silver"] == t["rounds"][4] == sum(n >= 35 for n in a["scores"][i])
        assert [int(x) for x in t["silver_by_start"]] == [v >= 35 for v in a["scores"][i]]
        assert t["rounds"] == sorted(t["rounds"], reverse=True)
        for m, original in zip(t["members"], a["teams"][i], strict=True):
            assert m["species"] == original["species"] and m["moves"] == original["moves"]
            assert m["item"] == original["item"]
    first, old = top[:2]
    assert [m["species"] for m in first["members"]] == ["Metagross", "Latios", "Ursaring"]
    assert [m["stats"] for m in first["members"][:2]] == [
        [146, 198, 144, 103, 104, 119],
        [154, 98, 94, 175, 140, 154],
    ]
    assert "Shadow Ball" not in first["members"][0]["moves"]
    assert "Shadow Ball" in old["members"][0]["moves"]
    assert top[9]["members"][0]["species"] == "Muk" and top[9]["srank"] == 2
    assert sum(t["srank"] <= 10 for t in top[:10]) == 5
    paired = list(zip(top[9]["silver_by_start"], top[10]["silver_by_start"], strict=True))
    assert [paired.count(tuple(k)) for k in ("10", "11", "01", "00")] == [237, 23, 78, 686]
    assert top[1]["srank"] == top[2]["srank"] == 3


def test_route_to_silver_counts_only_attempts_reaching_each_stage():
    raw = json.loads((guide.RESULTS / "p80.json").read_bytes())
    d = guide.field()
    for team in d["teams"]:
        scores = raw["scores"][team["index"]]
        counts = team["entrants"]
        assert counts == [
            d["n"],
            *team["rounds"][:4],
            scores.count(34) + team["silver"],
            team["silver"],
        ]
        assert prod(
            Fraction(b, a) for a, b in zip(counts[:-1], counts[1:], strict=True)
        ) == Fraction(team["silver"], d["n"])
    a, b = d["teams"][:2]
    assert a["entrants"][-2:] == [381, 280] and b["entrants"][-2:] == [322, 251]
    assert a["answers"] == dict(
        Electric=["Latios"],
        Fire=["Latios"],
        Ice=["Metagross"],
        Normal=["Metagross"],
        Ghost=["Ursaring"],
    )
    assert b["answers"]["Ghost"] == ["Dodrio"]


def test_fixed_scales_and_svg_geometry():
    data = guide.field()
    d = dict(data, teams=data["teams"][:2])
    wheels = guide.diagrams(d)
    assert len(wheels) == 14  # Eleven individual charts, two routes, one shared defense shape.
    a, b = d["teams"]
    assert a["route"] != b["route"] and a["defense"] == b["defense"]
    assert all(w.startswith("data:image/svg+xml;base64,") for w in wheels)
    assert d["limits"] == dict(stats=250, ivs=31, evs=252)
    assert d["teams"][0]["members"][0]["wheel"] == d["teams"][1]["members"][0]["wheel"]
    with pytest.raises(typst.TypstError):
        guide.compile_guide([dict(key="ivs", values=[32] * 6, limit=31)], "charts", "svg")


@pytest.mark.skipif(
    not (EMERALD_ROOT / "graphics/pokemon").is_dir(), reason="Pinned Emerald graphics required"
)
def test_printed_field_guide(tmp_path: Path):
    pics = portraits(EMERALD_ROOT)
    moves = metadata(EMERALD_ROOT)
    types = dict.fromkeys(
        moves[token]["type"]
        for mon in Streak(EMERALD_ROOT).brains[:3]
        for token in mon["moves"]
        if moves[token]["category"] != "Status"
    )
    assert tuple(types) == guide.SILVER_TYPES
    phone, printed, source, html = guide.publish(tmp_path, pics, moves)
    for file, pages in [(phone, 50), (printed, 25)]:
        assert len(re.findall(rb"/Type\s*/Page\b", file.read_bytes())) == pages
    data = json.loads(source.read_bytes())
    assert "pictures" not in data and "wheels" not in data
    assert data["moves"]["Shadow Ball"] == {"type": "Ghost", "category": "Physical"}
    assert data["moves"]["Feint Attack"] == {"type": "Dark", "category": "Special"}
    assert reader.podium(data, pics).count("<img") == 9
    assert "__GUIDE__" not in html.read_text()
    for key in ("practice", "trio-map", "tm-svg"):
        assert html.read_text().count(f'id="{key}"') == 1
    assert data["opponent_test"]["request"]["repeats"] == 2048
    # Walrein's source contains four stacked squares. The first one holds the portrait.
    entry = next(t for t in data["teams"] if t["members"][2]["species"] == "Walrein")
    payload = guide.sheet_inputs(dict(data, teams=[entry]), pics)
    page = Image.open(io.BytesIO(guide.compile_guide(payload, "phone", "png"))).convert("RGB")
    portrait = page.crop(
        (page.width * 0.72, page.height * 0.06, page.width * 0.92, page.height * 0.15)
    )
    rgb = portrait.tobytes()
    blue = sum(b > r + 70 for r, b in zip(rgb[::3], rgb[2::3], strict=True))
    assert blue > portrait.width * portrait.height / 10
