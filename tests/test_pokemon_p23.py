from pokemon.p18_results import combined


def test_rank_counts_and_lead_pairs():
    data = combined()
    ranks = data["ranks"]
    assert all(sum(r["subsets"]) == 12870 and sum(r["schedules"]) == 5000 for r in ranks)
    assert ranks[0]["subsets"][0] == 12870
    assert ranks[1]["subsets"][:2] == [6435, 6435]
    assert ranks[-1]["subsets"][-1] == 12870
    games = [g for r in data["lead"]["rounds"] for g in r["games"]]
    assert [sum(g["wins"][i] for g in games) for i in [0, 1]] == [19, 26]
