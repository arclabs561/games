"""P8 selection contracts without battle simulation."""

from pokemon.duel import BUDGETS, plan, select
from pokemon.tower import POLICIES


def test_budget_and_unique_preview_proposals():
    names = list("ABCDEFGHIJKL")
    for width in (16, 64, 0):
        search = plan(names, width, 1)
        batch = next(search)
        all_keys = []
        while True:
            all_keys.extend(batch)
            assert all(len(set(k[:3])) == 3 and k[-1] in POLICIES for k in batch)
            try:
                batch = search.send([0] * len(batch))
            except StopIteration:
                break
        assert len(all_keys) == len(set(all_keys)) == 128


def test_checkpoint_ties_preserve_proposal_order():
    calls = []

    def score(keys, split):
        assert split == "selection"
        calls.append(keys)
        return [0] * len(keys)

    trials = select(list("ABCDEFGHIJKL"), score)
    assert len(trials) == 15
    for trial in trials:
        first = trial["records"][0][0]
        assert [c["size"] for c in trial["checkpoints"]] == list(BUDGETS)
        assert all(
            tuple(c["team"]) == first[:-1] and c["player"] == first[-1]
            for c in trial["checkpoints"]
        )
