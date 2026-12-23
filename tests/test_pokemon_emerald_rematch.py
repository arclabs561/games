"""P15 bookkeeping, checked on counts with known contrasts."""

import json

import pytest

from pokemon.emerald_rematch import HERE, OPPONENTS, SEEDS, frozen, summarize


def rows():
    # Wins per 70 games. Revised moves add seven, the scripted opponent removes fourteen.
    def wins(opponent, name):
        return 40 + 7 * name.endswith("revised") - 14 * (opponent == "script")

    return [
        dict(
            seed=s,
            games=1,
            caps=0,
            counts={
                f"{o}/{p}/{n}": wins(o, n) if p == "late" else s + 20
                for o in OPPONENTS
                for p in ("late", "streak")
                for n in frozen()
            },
        )
        for s in SEEDS
    ]


def test_contrasts_have_the_stated_direction():
    result = summarize(rows())
    for opponent in OPPONENTS:
        for contrast in result["moves"][opponent].values():
            assert contrast["difference"] == pytest.approx(0.1)
    for contrast in result["opponents"].values():
        assert contrast["difference"] == pytest.approx(-0.2)
    assert result["streaks"]["script/streak/Salamence"] == dict(median=30.5, silver=6, gold=0)
    assert result["games"] == 20


def test_missing_or_repeated_seed_is_rejected():
    data = rows()
    with pytest.raises(ValueError, match="every seed"):
        summarize(data[:-1])
    with pytest.raises(ValueError, match="every seed"):
        summarize([*data[:-1], data[0]])


def test_frozen_teams_differ_only_in_the_lead_moves():
    teams = frozen()
    for name in ("Salamence", "Metagross"):
        stock, revised = teams[name], teams[name + " revised"]
        assert stock[1:] == revised[1:]
        assert dict(stock[0], moves=revised[0]["moves"]) == revised[0]


def test_committed_receipt_and_table_follow_from_seed_counts():
    receipt = json.loads((HERE / "results/p15-rematch.json").read_bytes())
    series = receipt["series"]
    rebuilt = summarize(
        [
            dict(seed=s, games=0, caps=0, counts={k: v[i] for k, v in series.items()})
            for i, s in enumerate(SEEDS)
        ]
    )
    for key in ("moves", "opponents", "streaks"):
        assert rebuilt[key] == receipt[key]
    report = (HERE / "results/p15-rematch.md").read_text()
    for opponent, title in (("script", "Script"), ("approximate", "Approximate")):
        for lead, c in receipt["moves"][opponent].items():
            low, high = c["interval"]
            row = (
                f"| {lead} | {title} | {c['stock']:,} ({c['stock'] / 1400:.1%}) "
                f"| {c['alternative']:,} ({c['alternative'] / 1400:.1%}) "
                f"| {100 * c['difference']:+.2f} | {100 * low:+.2f} to {100 * high:+.2f} |"
            )
            assert row in report
