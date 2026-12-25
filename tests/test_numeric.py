from tests.numeric import same


def test_only_rounding_is_forgiven():
    saved = {"p": 0.42227844090307287, "wins": [2955, 3195], "name": "a"}
    assert same(saved, saved | {"p": 0.422278440903073})
    assert not same(saved, saved | {"p": 0.42227845})
    assert not same(saved, saved | {"wins": [2955, 3196]})
    assert not same(saved, saved | {"wins": [2955]})
    assert not same(saved, saved | {"name": "b"})
    assert not same(saved, saved | {"extra": 1})
    assert not same([1], [True]) and not same([1], [1.0])
