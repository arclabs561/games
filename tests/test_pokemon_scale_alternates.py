from pokemon.scale_alternates import compare


def row(win, cap=False, trace="m1m1"):
    return [
        [int(win), cap, "" if cap else "p2" if (j // 2) % 2 == win else "p1", trace, []]
        for j in range(15)
    ]


def test_strict_swap_uses_same_role_policy_and_context():
    teams = [[[a], ["C"], ["D"], p] for a, p in [("A", "damage"), ("B", "damage"), ("E", "power")]]
    teams.append([["B"], ["D"], ["C"], "damage"])
    batch = dict(teams=teams, results=[row(True), row(False), row(True), row(True)])
    pair, context, counts = next(iter(compare(batch, tuple)))
    assert pair == ("A", "B")
    assert context == (0, "damage", (("C",), ("D",)))
    assert counts == (0, 15, 0, 0, 0, 0)
    assert len(list(compare(batch, tuple))) == 1


def test_caps_excluded_and_bench_no_switch_is_conservative():
    left, right = row(True), row(False)
    right[0] = row(False, True)[0]
    left[2][3] = "-s2"
    left[3][3] = "s2-"
    batch = dict(
        teams=[[["C"], [name], ["D"], "damage"] for name in ("A", "B")], results=[left, right]
    )
    assert list(compare(batch, tuple))[0][2] == (0, 14, 0, 0, 1, 13)
