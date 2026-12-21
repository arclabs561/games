from pokemon.tower_width import BUDGETS, POLICIES, WIDTHS, plan


def test_same_founders_and_equal_query_budget():
    names = [str(i) for i in range(201)]
    founders = []
    for width in WIDTHS:
        steps = plan(names, width, 1)
        batch = next(steps)
        founders.append(batch[:16])
        seen = set()
        while True:
            for k in batch:
                assert len(set(k[:3])) == 3 and k[3] in POLICIES
                assert k not in seen
                seen.add(k)
            try:
                batch = steps.send([int(k[0]) % 15 for k in batch])
            except StopIteration:
                break
        assert len(seen) == max(BUDGETS)
    assert all(x == founders[0] for x in founders)
