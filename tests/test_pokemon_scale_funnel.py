from pokemon.scale_funnel import aggregate, stages


def test_ties_and_champion_rank():
    batches = []
    for n, games in zip((64, 32, 16, 8), (15, 31, 62, 125), strict=True):
        rows = [[[1, False]] * games for _ in range(n)]
        batches.append(dict(teams=list(range(n)), results=rows))
    value = stages(dict(entrants=list(range(64)), champion=0), batches)
    assert value["tied_cutoffs"] == [True] * 4
    assert value["tied_group_sizes"] == [64, 32, 16, 8]
    assert value["champion_first_rank"] == 1
    assert value["champion_total"] == 233
    result = aggregate([dict(evolution=value, control=value)])
    assert result["evolution"]["champion_later_rate"] == 1
    assert result["paired_champions"]["final_ties"] == 1
    assert result["paired_champions"]["strict_reversal"] == 0
