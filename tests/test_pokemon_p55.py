import copy

import pytest

from pokemon.p55_analysis import picks, summarize


def selection():
    return [["LLLL"] * 6 + ["WWWW"] * 18, ["WWLL"] * 24, ["LLLL"] * 24, ["LLLL"] * 24]


def rows():
    return [
        dict(
            i=i,
            original=[["WL"] * 6 for _ in range(4)],
            rematch=[["WLWLWLWL"] * 6 for _ in range(4)],
            select=selection(),
            test=[
                ["LLLLLLLL"] * 8 + ["WWWWWWWW"] * 24,
                ["WWLLWWLL"] * 32,
                ["LLLLLLLL"] * 32,
                ["LLLLLLLL"] * 32,
            ],
            picks=[0, 1],
        )
        for i in range(64)
    ]


def test_rules_trade_mean_for_lower_tail_and_keep_tie_order():
    assert picks(selection()) == [0, 1]
    assert picks([["WWLL"] * 24 for _ in range(4)]) == [0, 0]


def test_tail_gain_does_not_advance_with_large_overall_loss():
    result = summarize(rows())
    assert result["changed"] == 64
    assert result["difference"]["mean"] == 0.5
    assert result["difference"]["interval"] == [0.5, 0.5]
    assert result["difference"]["overall"] == -0.25
    assert result["difference"]["crossfit"] == 0.5
    assert result["difference"]["p"] < 0.05
    assert not result["advance"]
    assert result["means"]["original"] == [0.5] * 4
    assert sum(result["counts"].values()) == 64 * 4 * (12 + 48 + 96 + 256)


def test_crossfit_does_not_reuse_lucky_half():
    data = rows()
    for row in data:
        row["test"][0] = ["LLLLWWWW"] * 16 + ["WWWWLLLL"] * 16
    result = summarize(data)
    assert result["rules"][0]["tail"] == 0.5
    assert result["rules"][0]["crossfit"] == 1


@pytest.mark.parametrize("fault", ["id", "pick", "code", "shape", "type"])
def test_rejects_invalid_records(fault):
    data = copy.deepcopy(rows())
    if fault == "id":
        data[-1]["i"] = 0
    elif fault == "pick":
        data[0]["picks"] = [1, 0]
    elif fault == "code":
        data[0]["test"][0][0] = "XXXXXXXX"
    elif fault == "shape":
        data[0]["test"][0].pop()
    else:
        data[0]["test"][0][0] = ["W"] * 8
    with pytest.raises(ValueError):
        summarize(data)
