from pokemon.p85 import analyze


def test_single_strong_lead_and_interchangeable_reserves():
    report = analyze([[[8, 8, 0, 0, 0, 0]]])
    assert report["leads"]["shortfall"] == 0
    assert report["random"]["miss"] == report["random"]["seven"] == 4 / 20
    assert report["random"]["shortfall"] == 8 * 4 / 20


def test_each_lead_has_one_good_reserve_order():
    report = analyze([[[8, 0, 8, 0, 8, 0]]])
    assert report["leads"]["miss"] == 1 / 8
    assert report["random"]["miss"] == 1 / 20
    assert report["improved"] == 0


def test_tied_at_zero_cannot_miss():
    report = analyze([[[0] * 6]])
    assert report["leads"]["shortfall"] == report["random"]["shortfall"] == 0
