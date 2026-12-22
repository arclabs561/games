import json

import pytest

from pokemon.scale_tree import prefix_counts, publish_tree, read_winners


def rows():
    return [
        dict(
            seed=1,
            generation=1,
            arm=arm,
            wins=230,
            champion=[[n, 0, "", ""] for n in trio] + ["damage"],
        )
        for arm, trio in [("evolution", ["A", "B", "C"]), ("control", ["A", "C", "B"])]
    ]


def test_tree_conserves_prefix_counts_and_order():
    counts = prefix_counts(rows())
    assert counts[()] == counts[("A",)] == 2
    assert counts[("A", "B")] == counts[("A", "B", "C")] == 1
    assert sum(v for k, v in counts.items() if len(k) == 3) == 2


def test_fixed_checkpoint_and_embedded_data(tmp_path):
    source = rows()
    (tmp_path / "races.jsonl").write_text("\n".join(map(json.dumps, source)) + "\nunfinished")
    assert read_winners(tmp_path, 1) == source
    out = tmp_path / "tree.html"
    assert publish_tree(tmp_path, 1, out)["appearances"] == 2
    html = out.read_text()
    embedded = html.split('<script id="data" type="application/json">')[1].split("</script>")[0]
    assert json.loads(embedded) == source


def test_reject_incomplete_or_duplicate(tmp_path):
    path = tmp_path / "races.jsonl"
    path.write_text(json.dumps(rows()[0]))
    with pytest.raises(ValueError, match="Incomplete"):
        read_winners(tmp_path, 1)
    path.write_text("\n".join([json.dumps(rows()[0])] * 2))
    with pytest.raises(ValueError, match="Duplicate"):
        read_winners(tmp_path, 1)
