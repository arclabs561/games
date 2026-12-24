from pokemon.p80_field import repeatable


def test_only_repeatable_routes_survive():
    free = {"resource": None}
    finite = {"resource": {"repeatable": False}}
    repeat = {"resource": {"repeatable": True}}
    actual = repeatable({"A": [finite, free], "B": [finite], "C": [repeat], "D": [None]})
    assert actual == {"A": [free], "B": [], "C": [repeat], "D": [None]}
