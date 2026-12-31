"""The self-play player for Gen 3 OU: its bookkeeping, and the engine where one is installed."""

import importlib.util
import json

import numpy as np
import pytest

from pokemon.ou import engine

HAS_TORCH = importlib.util.find_spec("torch") is not None
needs_torch = pytest.mark.skipif(not HAS_TORCH, reason="PyTorch is not in this environment")


def has_engine() -> bool:
    try:
        engine.library()
    except FileNotFoundError:
        return False
    return True


@needs_torch
def test_gains_match_a_battle_worked_by_hand():
    from pokemon.ou.train import gains

    # One seat chooses at steps 0 and 2, wins after step 2, then opens a new battle at step 3.
    need = np.array([[True], [False], [True], [True]])
    values = np.array([[0.5], [0], [0.6], [0.4]], np.float32)
    done = np.array([[False], [False], [True], [False]])
    results = np.array([[0], [0], [1], [0]], np.float32)
    out = gains(need, values, done, results, np.array([0.7], np.float32), 0.5)
    # Step 3: 0.7 - 0.4. Step 2: 1 - 0.6. Step 0: 0.6 - 0.5, plus half of step 2's.
    assert out[:, 0] == pytest.approx([0.1 + 0.5 * 0.4, 0, 0.4, 0.3])


@needs_torch
def test_rating_each_action_takes_the_luck_of_later_draws_out_of_the_credit():
    """One choice that does nothing, then a coin toss between a sure win and a sure loss."""
    from pokemon.ou.train import gains

    battles = 1000
    won = np.arange(battles) % 2 == 0
    need = np.ones((2, battles), bool)
    done, results = np.zeros((2, battles), bool), np.zeros((2, battles), np.float32)
    done[1], results[1] = True, won
    # Before each choice the chance is even. After the second one it is settled.
    values = np.full((2, battles), 0.5, np.float32)
    took = np.stack([np.full(battles, 0.5), won]).astype(np.float32)
    after = np.full(battles, np.nan, np.float32)
    plain = gains(need, values, done, results, after, 0.8)
    rated = gains(need, values, done, results, after, 0.8, took=took)
    # The second choice earns what it won either way. Only the plain rule blames the first for it.
    assert np.allclose(plain[1], won - 0.5) and np.allclose(rated[1], won - 0.5)
    assert np.allclose(np.abs(plain[0]), 0.4) and np.allclose(rated[0], 0)
    # Raters that are wrong still leave the right credit on average when nothing is cut short.
    took[0] += 0.2
    assert gains(need, values, done, results, after, 1.0, took=took)[0].mean() == pytest.approx(0)


@needs_torch
def test_a_choice_with_nothing_after_it_is_neutral():
    from pokemon.ou.train import gains

    one = np.array([[True]])
    none = np.array([np.nan], np.float32)
    out = gains(one, np.array([[0.3]], np.float32), ~one, np.zeros((1, 1)), none, 0.95)
    assert out[0, 0] == 0


@needs_torch
def test_battles_come_in_pairs_with_teams_exchanged():
    from pokemon.ou.evaluate import interval, schedule

    who, seeds = schedule(50, 7, 3)
    assert (who[::2] == who[1::2, ::-1]).all()
    assert (seeds[::2] == seeds[1::2]).all()
    assert (who[:, 0] != who[:, 1]).all()
    # Whoever holds the stronger team wins, so every pair is split and nothing is uncertain.
    assert interval(np.tile([1.0, 0.0], 50)) == (0.5, 0.5, 0.5)


@needs_torch
@pytest.mark.parametrize("sums", [0, 1])
def test_the_network_never_picks_an_illegal_action_and_ignores_bench_order(sums):
    from pokemon.ou.net import COLUMNS, Net, torch

    torch.manual_seed(0)
    net = Net(32, 2, 2, sums).eval()
    rows = torch.rand(8, engine.OBS)
    rows[:, 121::122] = 0  # nobody is active, so all six of ours are alike in kind
    mask = torch.ones(8, engine.ACTIONS)
    mask[:, 3] = 0
    logp, value = net(rows[:, COLUMNS], mask)
    assert (logp.exp()[:, 3] == 0).all()
    order = torch.tensor([2, 0, 1, 3, 4, 5])
    other = rows.clone()
    other[:, :732] = rows[:, :732].view(8, 6, 122)[:, order].reshape(8, -1)
    seen = engine.OBS - 84
    other[:, seen : seen + 42] = rows[:, seen : seen + 42].view(8, 6, 7)[:, order].reshape(8, -1)
    logp2, value2 = net(other[:, COLUMNS], mask)
    assert torch.allclose(logp2[:, :6], logp[:, order], atol=1e-5)
    assert torch.allclose(value2, value, atol=1e-5)


@needs_torch
def test_with_sums_the_order_of_moves_says_nothing_and_which_one_is_running_out_does():
    from pokemon.ou.net import COLUMNS, Net, torch

    torch.manual_seed(0)
    net = Net(32, 2, 2, sums=1).eval()
    rows = torch.rand(8, engine.OBS)
    rows[:, 121:1464:122] = 0
    seen = engine.OBS - 84
    moves = rows[:, :1464].reshape(8, 12, 122)[..., 23:67].reshape(8, 12, 4, 11)
    moves[..., 0] = torch.randint(1, 300, (8, 12, 4)).float()
    order = torch.tensor([2, 0, 3, 1])

    def play(moves, shown):
        x = rows.clone()
        mons = x[:, :1464].reshape(8, 12, 122)
        mons[..., 23:67] = moves.reshape(8, 12, 44)
        x[:, :1464] = mons.reshape(8, -1)
        ours = x[:, seen : seen + 42].reshape(8, 6, 7)
        ours[..., 1:5] = shown
        x[:, seen : seen + 42] = ours.reshape(8, -1)
        return net(x[:, COLUMNS], torch.ones(8, engine.ACTIONS))[1]

    shown = torch.randint(2, (8, 6, 4)).float()
    first = play(moves, shown)
    assert torch.allclose(play(moves[:, :, order], shown[..., order]), first, atol=1e-5)
    # Column 7 of a move is what is left of its PP. Give each move the PP of another.
    swapped = moves.clone()
    swapped[..., 7] = moves[..., order, 7]
    assert not torch.allclose(play(swapped, shown), first, atol=1e-5)


@needs_torch
def test_cutting_rows_in_blocks_keeps_exactly_the_columns_the_network_reads():
    from pokemon.ou.net import COLUMNS, SIZE, cut

    # Every column holds its own number that half precision keeps, so a missing or moved one shows.
    own = np.arange(1000, 1000 + engine.OBS, dtype=np.uint16).view(np.float16)
    rows = np.stack([own, -own, own[::-1]]).astype(np.float32)
    got = cut(rows)
    assert got.shape == (3, SIZE) and got.dtype == np.float16
    assert (got == rows[:, COLUMNS]).all()
    assert len(np.unique(got[0])) == SIZE


@pytest.mark.skipif(not has_engine(), reason="the battle engine is not built here")
def test_the_engine_repeats_itself_and_every_battle_has_one_winner():
    teams = json.loads((engine.library().parents[5] / "teams.json").read_text())["test"][:8]

    def run() -> list:
        e = engine.Engine(8, 2, teams)
        rng = np.random.default_rng(5)

        def stage() -> None:
            for i in range(8):
                e.stage(i, rng.choice(len(teams), 2, replace=False), rng.integers(65536, size=4))

        stage()
        e.reset()
        out = []
        while len(out) < 20:
            stage()
            chance = rng.random((8, 2, engine.ACTIONS)) * e.mask
            done, result = e.step(np.where(e.need == 1, chance.argmax(2), -1).astype(np.int32))
            out += [(int(i), float(result[i])) for i in np.flatnonzero(done)]
        e.close()
        return out

    first = run()
    assert first == run()
    assert {r for _, r in first} <= {0.0, 0.5, 1.0}
    assert len({r for _, r in first}) > 1


@pytest.mark.skipif(not has_engine(), reason="the battle engine is not built here")
def test_a_battle_both_sides_lose_together_is_a_draw():
    bomb = "Electrode||Leftovers|Static|explosion||252,,,,,|M||||"
    frail = "Abra||Leftovers|Synchronize|splash|||M||||"
    for teams in ([bomb, frail], [frail, bomb]):
        e = engine.Engine(1, 1, teams)
        e.stage(0, [0, 1], [1, 2, 3, 4])
        e.reset()
        e.stage(0, [0, 1], [1, 2, 3, 4])
        done, result = e.step(np.array([[6, 6]], np.int32))
        e.close()
        assert (bool(done[0]), float(result[0])) == (True, 0.5)


@needs_torch
def test_repeated_looks_rarely_call_equal_players_different_and_find_a_real_gap():
    from pokemon.ou.evaluate import PROOF, evidence

    rng = np.random.default_rng(0)

    def called(chance: float) -> float:
        # Looks after every block of 100 pairs, up to 2,000.
        runs = rng.binomial(2, chance, size=(400, 2000)) / 2
        return float(np.mean([evidence(r)[99::100].max() >= PROOF for r in runs]))

    assert called(0.5) <= 0.05
    assert called(0.55) >= 0.95


@needs_torch
@pytest.mark.skipif(not has_engine(), reason="the battle engine is not built here")
def test_a_continued_run_uses_the_learning_rate_it_is_given(tmp_path):
    from pokemon.ou.net import torch
    from pokemon.ou.train import main

    teams = engine.library().parents[5] / "teams.json"
    small = ["battles=8", "threads=1", "steps=8", "minibatch=16", "width=16", "heads=2", "layers=1"]
    main(tmp_path, teams, 1e-6, small)
    first = torch.load(tmp_path / "latest.pt", weights_only=True)["done"]["minutes"]
    main(tmp_path, teams, first + 1e-6, ["lr=0.0001"])
    saved = torch.load(tmp_path / "latest.pt", weights_only=True)
    assert saved["done"]["rounds"] == 2
    assert [g["lr"] for g in saved["optimizer"]["param_groups"]] == [0.0001]


@needs_torch
@pytest.mark.skipif(not has_engine(), reason="the battle engine is not built here")
def test_groups_of_battles_played_in_turn_give_what_each_gives_alone():
    from pokemon.ou.train import SETTINGS, Actor, collect

    teams = json.loads((engine.library().parents[5] / "teams.json").read_text())["test"][:8]
    s = SETTINGS | dict(steps=40)

    class Fixed(Actor):
        """Chooses by what it sees, so that nothing but the battle itself can change a choice."""

        def ask(self, need, x, mask):
            x = x.numpy()
            luck = (x.astype(np.float64).sum(1)[:, None] * np.arange(1, engine.ACTIONS + 1)) % 1
            win = x[:, :50].mean(1).astype(np.float32) % 1
            return (luck * (mask > 0) + mask).argmax(1).astype(np.int32), win - 1, win

    def actors() -> list[Actor]:
        return [
            Fixed(engine.Engine(6, 2, teams), None, len(teams), s, "cpu", seed) for seed in (3, 4)
        ]

    alone, together = [a.collect() for a in actors()], collect(actors())
    assert not np.array_equal(alone[0][0]["x"], alone[1][0]["x"])
    for k, v in together[0].items():
        assert np.array_equal(v, np.concatenate([d[k] for d, _ in alone])), k
    assert together[1] == {k: sum(seen[k] for _, seen in alone) for k in together[1]}
    assert together[1]["games"] > 0


@needs_torch
def test_only_the_most_surprising_results_are_learned_from_and_better_or_worse_count_alike():
    from pokemon.ou.net import torch
    from pokemon.ou.train import SETTINGS, learn

    class Seen(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.weight, self.rows = torch.nn.Parameter(torch.zeros(2)), []

        def forward(self, x, mask):
            self.rows += x[:, 0].int().tolist()
            return torch.log_softmax(self.weight.expand(len(x), 2), -1), self.weight[:1] * x[:, 0]

    n = 64
    gain = np.random.default_rng(0).permutation(np.linspace(-0.3, 0.5, n)).astype(np.float32)
    data = dict(
        x=np.arange(n, dtype=np.float32)[:, None],
        mask=np.ones((n, 2), np.uint8),
        act=np.zeros(n, np.int64),
        logp=np.full(n, np.log(0.5), np.float32),
        value=np.full(n, 0.4, np.float32),
        gain=gain,
    )
    for keep, left in ((1.0, 64), (0.5, 32), (0.25, 16)):
        net = Seen()
        optimizer = torch.optim.Adam(net.parameters())
        learn(net, Seen(), optimizer, data, SETTINGS | dict(minibatch=8, keep=keep), "cpu")
        # The middle is 0.1, so results from 0.5 and from -0.3 are equally far from it.
        far = np.argsort(-np.abs(gain - 0.1))[:left]
        assert sorted(net.rows) == sorted(far.tolist())


@needs_torch
@pytest.mark.skipif(not has_engine(), reason="the battle engine is not built here")
def test_an_older_opponent_has_one_seat_in_its_share_and_is_not_learned_from():
    from pokemon.ou.net import Net, torch
    from pokemon.ou.train import SETTINGS, Actor, collect

    teams = json.loads((engine.library().parents[5] / "teams.json").read_text())["test"][:8]
    s = SETTINGS | dict(steps=150)
    torch.manual_seed(0)
    net, olds = Net(16, 2, 1), [Net(16, 2, 1), Net(16, 2, 1)]
    for old in olds:  # always the last action allowed, which `net` does not
        old.forward = lambda x, mask: (
            torch.arange(engine.ACTIONS) * 50.0 + torch.where(mask > 0, 0.0, -1e9),
            torch.zeros(len(x)),
        )
    actors = [
        Actor(engine.Engine(8, 2, teams), net, len(teams), s, "cpu", 3 + k, old=old, share=0.5)
        for k, old in enumerate(olds)
    ]
    ended = []
    for a in actors:
        a.engine.step = lambda actions, step=a.engine.step: ended.append(step(actions)) or ended[-1]
    data, seen = collect(actors)
    battle, seat = np.divmod(data["seat"], 2)
    shared = battle < 4
    assert (seat[shared] == battle[shared] % 2).all() and set(battle[shared]) == set(range(4))
    assert {(b, k) for b, k in zip(battle, seat, strict=True) if b >= 4} == {
        (b, k) for b in range(4, 8) for k in (0, 1)
    }
    # Every part belongs to the same rows, and all of them are choices of the current network.
    assert len({len(v) for v in data.values()}) == 1
    x, mask = data["x"].float(), torch.from_numpy(data["mask"])
    with torch.no_grad():
        logp, win = net(x, mask)
    taken = logp.gather(1, torch.from_numpy(data["act"])[:, None])[:, 0]
    assert torch.allclose(taken, torch.from_numpy(data["logp"]), atol=1e-4)
    assert torch.allclose(torch.sigmoid(win), torch.from_numpy(data["value"]), atol=1e-4)
    # Seat 0 is the current network's in battles 0 and 2, seat 1 in battles 1 and 3.
    met = [(b, result[b]) for over, result in ended for b in range(4) if over[b]]
    assert 0 < len(met) < seen["games"] and seen["met"] == len(met)
    assert seen["beat"] == sum(1 - r if b in (1, 3) else r for b, r in met) != len(met) / 2


@needs_torch
def test_opponents_are_old_enough_and_from_the_later_half_of_the_run(tmp_path):
    from pokemon.ou.train import elders

    for m in (0, 10, 20, 30, 40):
        (tmp_path / f"net-{m:05}.pt").touch()
    (tmp_path / "latest.pt").touch()
    told = {t: [int(p.stem[4:]) for p in elders(tmp_path, t, 10)] for t in (5, 10, 20, 31, 45)}
    assert told == {5: [], 10: [], 20: [10], 31: [20], 45: [30]}


@needs_torch
@pytest.mark.skipif(not has_engine(), reason="the battle engine is not built here")
def test_a_run_meets_its_own_older_saves(tmp_path):
    from pokemon.ou.net import torch
    from pokemon.ou.train import main

    teams = engine.library().parents[5] / "teams.json"
    small = ["battles=8", "threads=1", "steps=150", "minibatch=16", "width=16", "heads=2"]
    main(tmp_path, teams, 1e-6, [*small, "layers=1", "past=1"])
    saved = torch.load(tmp_path / "latest.pt", weights_only=True)
    saved["done"]["minutes"] = 50.0  # as if it had trained for long
    torch.save(saved, tmp_path / "latest.pt")
    (tmp_path / "net-00000.pt").rename(tmp_path / "net-00026.pt")
    main(tmp_path, teams, 50 + 1e-6, [])
    first, second = map(json.loads, (tmp_path / "log.jsonl").open())
    assert "beat" not in first and 0 <= second["beat"] <= 1
    assert second["choices"] - first["choices"] < 0.7 * first["choices"]  # one seat of two


@needs_torch
@pytest.mark.skipif(not has_engine(), reason="the battle engine is not built here")
def test_a_run_can_learn_to_beat_a_network_that_stays_as_it_is(tmp_path):
    from pokemon.ou import train
    from pokemon.ou.net import load, torch

    teams = engine.library().parents[5] / "teams.json"
    small = ["battles=8", "threads=1", "steps=150", "minibatch=16", "heads=2", "layers=1"]
    # The foe may be of another size, as an older recipe would be.
    train.main(tmp_path / "foe", teams, 1e-6, [*small, "width=24"])
    foe, seen = tmp_path / "foe/net-00000.pt", []
    before, ask = foe.read_bytes(), train.answer

    def answer(net, x, *rest, **more):
        seen.append((sum(p.numel() for p in net.parameters()), len(x)))
        return ask(net, x, *rest, **more)

    train.answer = answer
    try:
        train.main(tmp_path / "run", teams, 1e-6, [*small, "width=16", "past=1", f"foe={foe}"])
    finally:
        train.answer = ask
    row = json.loads((tmp_path / "run/log.jsonl").read_text())
    asked = {n: sum(k for m, k in seen if m == n) for n, _ in seen}
    theirs = sum(p.numel() for p in load(str(foe), "cpu").parameters())
    # Each has one seat of every battle, and only ours is learned from.
    assert len(asked) == 2 and 0.6 < asked.pop(theirs) / sum(asked.values()) < 1.6
    assert 0 <= row["beat"] <= 1 and row["choices"] <= sum(asked.values())
    assert foe.read_bytes() == before
    saved = torch.load(tmp_path / "run/latest.pt", weights_only=True)
    assert saved["settings"]["foe"] == str(foe)
    with pytest.raises(SystemExit, match="share"):
        train.main(tmp_path / "wrong", teams, 1e-6, [*small, f"foe={foe}"])


@needs_torch
@pytest.mark.skipif(not has_engine(), reason="the battle engine is not built here")
def test_the_coach_is_shown_the_row_the_other_side_has_at_that_moment():
    from pokemon.ou.net import Coach, cut, torch
    from pokemon.ou.train import SETTINGS, Actor, collect

    teams = json.loads((engine.library().parents[5] / "teams.json").read_text())["test"][:8]
    s = SETTINGS | dict(steps=40)
    torch.manual_seed(0)
    coach = Coach(16, 2, 1)

    class Watched(Actor):
        theirs: list[np.ndarray]

        def ask(self, need, x, mask):
            rows = cut(self.engine.obs.reshape(2 * self.engine.n, -1))
            self.theirs.append(rows[np.flatnonzero(need) ^ 1])
            pick = (np.random.default_rng(len(self.theirs)).random(mask.shape) * mask).argmax(1)
            return pick.astype(np.int32), np.full(len(x), -1.0, np.float32), np.zeros(len(x))

    actors = [
        Watched(engine.Engine(6, 2, teams), None, len(teams), s, "cpu", seed, coach)
        for seed in (3, 4)
    ]
    waited = 0
    for _ in range(8):  # later rounds start in the middle of battles, some with one side waiting
        for a in actors:
            a.theirs = []
        data, _ = collect(actors)
        want = np.concatenate([row for a in actors for row in a.theirs])
        x = data["x"].numpy()
        pool = np.concatenate([x, data["more"].numpy()])
        assert (pool[data["other"]] == want).all()
        waited += (data["other"] >= len(x)).sum()
        own, other = torch.from_numpy(x).float(), torch.from_numpy(want).float()
        with torch.no_grad():
            odds, back = coach(own, other), coach(other, own)
        assert torch.allclose(odds, -back, atol=1e-5)
        assert data["value"] == pytest.approx(torch.sigmoid(odds).numpy(), abs=1e-4)
    assert waited  # rows from before a round were needed


@needs_torch
@pytest.mark.skipif(not has_engine(), reason="the battle engine is not built here")
@pytest.mark.parametrize("each", [0, 1])
def test_a_run_with_a_coach_continues_with_the_same_coach(tmp_path, each):
    from pokemon.ou.net import torch
    from pokemon.ou.train import main

    teams = engine.library().parents[5] / "teams.json"
    small = ["battles=8", "pools=2", "threads=1", "steps=16", "minibatch=16", "width=16", "heads=2",
             "layers=1", "coach=16", f"each={each}"]  # fmt: skip
    main(tmp_path, teams, 1e-6, small)
    first = torch.load(tmp_path / "latest.pt", weights_only=True)
    main(tmp_path, teams, first["done"]["minutes"] + 1e-6, ["lr=0.0"])
    second = torch.load(tmp_path / "latest.pt", weights_only=True)
    assert second["done"]["rounds"] == 2
    for a, b in zip(first["coach"][0].values(), second["coach"][0].values(), strict=True):
        assert torch.equal(a, b)
    log = [json.loads(line) for line in (tmp_path / "log.jsonl").read_text().splitlines()]
    assert all(0 < row["coach"] < 1.5 for row in log)


@needs_torch
def test_a_coach_that_rates_each_action_knows_whose_parts_are_whose():
    from pokemon.ou.net import Coach, torch

    # Both hands come out of one network with the same roles. One part of each is exchanged.
    torch.manual_seed(0)
    coach = Coach(16, 2, 1, each=1)
    hands = torch.randn(2, 17 + 4 + 16, 16)
    turned = hands.clone()
    turned[0, 8], turned[1, 8] = hands[1, 8], hands[0, 8]
    odds = []
    for both in (hands, turned):
        coach.net.read = lambda _, both=both: both
        odds.append(coach(hands[:1], hands[1:]))
    # Untrained, it answers faintly. Without a mark only rounding is left, about 1e-7.
    assert (odds[0] - odds[1]).abs().max() > 1e-5


@needs_torch
@pytest.mark.skipif(not has_engine(), reason="the battle engine is not built here")
def test_a_coach_that_rates_each_action_learns_which_one_wins():
    """Battles where only the choice of the first legal action wins, whatever the rows say."""
    from pokemon.ou.net import Coach, Net, torch
    from pokemon.ou.train import SETTINGS, Actor, collect, learn

    teams = json.loads((engine.library().parents[5] / "teams.json").read_text())["test"][:8]
    torch.manual_seed(0)
    np.random.seed(0)
    s = SETTINGS | dict(steps=6, minibatch=32, width=16, heads=2, layers=1, lr=1e-2)
    net, average, coach = Net(16, 2, 1), Net(16, 2, 1), Coach(16, 2, 1, each=1)
    actor = Actor(engine.Engine(12, 1, teams), net, len(teams), s, "cpu", 5, coach)
    data, _ = collect([actor])
    with torch.no_grad():
        odds = coach(data["x"].float(), torch.cat([data["x"], data["more"]])[data["other"]].float())
    chance = net(data["x"].float(), torch.from_numpy(data["mask"]))[0].exp()
    assert data["value"] == pytest.approx((torch.sigmoid(odds) * chance).sum(1).detach(), abs=1e-4)
    first = data["act"] == data["mask"].argmax(1)
    data["value"], data["gain"] = (
        np.full(len(first), 0.5, np.float32),
        first.astype(np.float32) - 0.5,
    )
    parts = [torch.optim.Adam(n.parameters(), lr=s["lr"]) for n in (net, coach)]
    for _ in range(30):
        learn(net, average, parts[0], data, s, "cpu", coach=(coach, parts[1]))
    with torch.no_grad():
        odds = coach(data["x"].float(), torch.cat([data["x"], data["more"]])[data["other"]].float())
    best = odds.masked_fill(torch.from_numpy(data["mask"]) == 0, -1e9).argmax(1).numpy()
    several = data["mask"].sum(1) > 1
    assert (best == data["mask"].argmax(1))[several].mean() > 0.7


@needs_torch
def test_the_magnet_pulls_choices_toward_the_averaged_weights():
    """With nothing to gain from any choice, only the magnet can move the network."""
    from pokemon.ou.net import COLUMNS, Net, torch
    from pokemon.ou.train import SETTINGS, learn

    rng = np.random.default_rng(0)
    n = 64
    mask = (rng.random((n, engine.ACTIONS)) < 0.6).astype(np.uint8)
    mask[:, 0] = 1
    data = dict(x=np.zeros((n, len(COLUMNS)), np.float16), mask=mask, act=np.zeros(n, np.int64),
                logp=np.zeros(n, np.float32), value=rng.random(n, np.float32),
                gain=np.zeros(n, np.float32))  # fmt: skip

    def moved(magnet: float) -> tuple[float, float]:
        torch.manual_seed(0)
        net, average = Net(16, 2, 1), Net(16, 2, 1).requires_grad_(False)
        with torch.no_grad():
            average.act.weight.normal_()  # firm preferences, far from the new network's even ones
        x, legal = torch.zeros(n, len(COLUMNS)), torch.from_numpy(mask)

        def apart() -> float:
            with torch.no_grad():
                was, now = (m(x, legal)[0].clamp(min=-50) for m in (average, net))
            return float((was.exp() * (was - now)).sum(1).mean())

        before = apart()
        optimizer = torch.optim.Adam(net.parameters(), lr=1e-3)
        s = SETTINGS | dict(minibatch=n, magnet=magnet, value=0.0, entropy=0.0, average=1.0)
        for _ in range(100):
            learn(net, average, optimizer, data, s, "cpu")
        return before, apart()

    before, after = moved(1.0)
    assert after < before / 2
    before, after = moved(0.0)
    assert after == pytest.approx(before)


@needs_torch
def test_an_experiment_is_not_credited_to_the_choices_before_it():
    from pokemon.ou.train import gains

    every = np.array([[True], [True]])
    values = np.array([[0.5], [0.6]], np.float32)
    done, results = np.array([[False], [True]]), np.array([[0], [0]], np.float32)
    none = np.array([np.nan], np.float32)
    out = gains(every, values, done, results, none, 0.5, np.array([[False], [True]]))
    # The experiment lost and is told so. The first choice only led from 0.5 to 0.6.
    assert out[:, 0] == pytest.approx([0.1, -0.6])


@needs_torch
def test_a_dismissed_winning_move_comes_back_only_if_it_is_tried():
    """Move 1 always wins and move 0 wins half the time, but the network plays 1 once in a million."""
    from pokemon.ou.net import torch
    from pokemon.ou.train import RARE, SETTINGS, answer, learn

    class Table(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.logits = torch.nn.Parameter(torch.tensor([14.0, 0.0, 0.0, 0.0]))

        def forward(self, x, mask):
            logits = self.logits.expand(len(x), 4).masked_fill(mask == 0, -1e9)
            return torch.log_softmax(logits, -1), torch.zeros(len(x))

    n = 512
    x = np.zeros((n, 1), np.float32)
    mask = np.tile(np.array([1, 1, 1, 0], np.uint8), (n, 1))

    def played(tries: float) -> float:
        torch.manual_seed(0)
        net, average = Table(), Table().requires_grad_(False)
        optimizer = torch.optim.Adam(net.parameters(), lr=0.05)
        s = SETTINGS | dict(minibatch=n, value=0.0, entropy=0.0, tries=tries)
        for _ in range(300):
            with torch.no_grad():
                act, logp, value = answer(net, x, mask.copy(), "cpu", tries=tries)
                own = net(torch.from_numpy(x), torch.from_numpy(mask))[0][0].numpy()
            assert (act != 3).all() and logp == pytest.approx(own[act])
            if tries == 1.0:
                assert (own[act] < np.log(RARE)).all()  # each has such a move at the start
                return 0.0
            gain = np.choose(act, [0.0, 0.5, -0.5]).astype(np.float32)
            data = dict(x=x, mask=mask, act=act.astype(np.int64), logp=logp, value=value, gain=gain)
            learn(net, average, optimizer, data, s, "cpu")
        return float(torch.softmax(net.logits.detach(), 0)[1])

    played(1.0)
    assert played(0.0) < 0.01
    assert played(0.05) > 0.9
