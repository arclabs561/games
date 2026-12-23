from pokemon.p28 import analyze


def test_confirmation_pairs_schedules():
    result = analyze([[10] * 128, [20] * 128, [23] * 128])
    assert result["difference"] == 3
    assert result["interval"] == [3, 3]
