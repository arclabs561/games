"""Trace guide entries to the complete P80 results and check both print layouts."""

import json
import re
from pathlib import Path

import pytest
import typst

from pokemon import reader
from pokemon import trio_guide as guide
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
    assert top[1]["srank"] == top[2]["srank"] == 3


def test_fixed_scales_and_svg_geometry():
    data = guide.field()
    d = dict(teams=data["teams"][:2], limits=data["limits"])
    wheels = guide.diagrams(d)
    assert len(wheels) == 11  # Four stat profiles, four IV spreads and three EV spreads.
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
    phone, printed, source, html = guide.publish(tmp_path, pics, metadata(EMERALD_ROOT))
    for file, pages in [(phone, 50), (printed, 25)]:
        assert len(re.findall(rb"/Type\s*/Page\b", file.read_bytes())) == pages
    data = json.loads(source.read_bytes())
    assert "pictures" not in data and "wheels" not in data
    assert data["moves"]["Shadow Ball"] == {"type": "Ghost", "category": "Physical"}
    assert data["moves"]["Feint Attack"] == {"type": "Dark", "category": "Special"}
    assert reader.podium(data, pics).count("<img") == 9
    assert "__GUIDE__" not in html.read_text()
