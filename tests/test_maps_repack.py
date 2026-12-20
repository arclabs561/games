"""Check every witness independently and reproduce the seeded experiment."""

import json

from maps import repack


def test_reproduce():
    assert repack.results() == json.loads(repack.OUT.read_text())


def test_witnesses():
    source, groups, names, lab, requests = repack.inputs()
    result = json.loads(repack.OUT.read_text())
    lightness = dict(zip(names, lab[:, 0], strict=True))
    for objective, metric in (("second", "second_kept"), ("top_five", "top_five_kept")):
        loss = result["losses"][objective]
        assert [row["seed"] for row in loss["runs"]] == list(repack.SEEDS)
        assert loss["range"] == [
            min(row[metric] for row in loss["runs"]),
            max(row[metric] for row in loss["runs"]),
        ]
        assert loss["best"][metric] == loss["range"][1]
        for run in loss["runs"]:
            sections = run["sections"]
            flat = [name for section in sections for name in section]
            assert sorted(flat) == sorted(names)
            assert len(sections) == 6
            assert run["sizes"] == list(map(len, sections))
            assert all(0 < len(section) <= 24 for section in sections)
            location = {name: i for i, section in enumerate(sections) for name in section}
            assert all(len({location[name] for name in group}) == 1 for group in groups)
            assert all(
                location[name] == location[target] for name, target in source["nearest"].items()
            )
            assert run["first_kept"] == 139
            assert run["second_kept"] == sum(
                location[name] == location[targets[1]] for name, targets in requests.items()
            )
            assert run["top_five_kept"] == sum(
                location[name] == location[target]
                for name, targets in requests.items()
                for target in targets
            )
            assert all(
                section == sorted(section, key=lambda name: (lightness[name], name))
                for section in sections
            )
