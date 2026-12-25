import numpy as np

from pokemon.evolve import coevolve, tune

SOURCE = tune.BASE.read_text()


def test_the_strongest_mix_is_even_and_copies_change_nothing():
    # Rock, paper, scissors and a player that loses to all three.
    rates = np.array(
        [[0.5, 0.1, 0.9, 0.9], [0.9, 0.5, 0.1, 0.9], [0.1, 0.9, 0.5, 0.9], [0.1, 0.1, 0.1, 0.5]]
    )
    p = coevolve.mix(rates)
    np.testing.assert_allclose(p[:3], 1 / 3, atol=0.03)
    assert p[3] < 0.01
    # Four more copies of rock share its weight, so scissors does not look stronger.
    which = [0, 0, 0, 0, 0, 1, 2, 3]
    many = rates[np.ix_(which, which)]
    q = coevolve.mix(many)
    assert abs(q[:5].sum() - p[0]) < 0.03
    np.testing.assert_allclose((many @ q)[4:], rates @ p, atol=0.03)
    # The plain average does change: paper gains 14 points from the copies.
    assert many.mean(1)[5] - rates.mean(1)[1] > 0.1


def test_ratings_recover_strength_from_noisy_contests():
    rng = np.random.default_rng(0)
    true = np.array([-1.0, 0.0, 1.0])
    pairs = np.array([rng.choice(3, 2, replace=False) for _ in range(3000)])
    scores = (rng.random(3000) < coevolve.chance(true[pairs[:, 0]] - true[pairs[:, 1]])).astype(
        float
    )
    players = [dict(how="start", parents=[])] * 3
    found, _ = coevolve.ratings(pairs, scores, coevolve.prior(players))
    np.testing.assert_allclose(found - found.mean(), true, atol=0.15)


def test_children_take_each_gene_from_a_parent_or_move_it():
    places = tune.genes(SOURCE)
    other = tune.build(SOURCE, places, np.full(len(places), 0.7))
    kid = coevolve.child(np.random.default_rng(1), SOURCE, other)
    assert coevolve.species(kid) == coevolve.species(SOURCE) == coevolve.species(other)

    def values(s):
        return np.array([float(s[a:b]) for a, b in tune.genes(s)])

    mum, dad, own = values(SOURCE), values(other), values(kid)
    same = np.isclose(own, mum, atol=1e-4) | np.isclose(own, dad, atol=1e-4)
    assert 0.4 < same.mean() < 0.95
    assert np.isclose(own, mum, atol=1e-4).any() and np.isclose(own, dad, atol=1e-4).any()


def test_a_changed_rule_makes_a_new_species():
    changed = SOURCE.replace("const kill = best", "const kill = !doll && best", 1)
    assert changed != SOURCE
    assert coevolve.species(changed) != coevolve.species(SOURCE)


def test_a_child_starts_from_its_parents_and_luck_does_not_own_the_mix():
    players = [dict(how="start", parents=[]) for _ in range(4)]
    players.append(dict(how="genes", parents=[0, 0]))
    pairs = np.array([[0, 1]] * 60 + [[2, 3]] * 2)
    scores = np.array([0.8] * 60 + [1.0] * 2)
    w, _ = coevolve.ratings(pairs, scores, coevolve.prior(players))
    assert abs(w[4] - w[0]) < 0.01 and w[0] - w[1] > 0.8
    # Two wins are weak evidence: player 2 must not become the only opponent.
    _, p, error = coevolve.judge(np.random.default_rng(0), players, pairs, scores)
    assert p[2] < 0.6 and p[0] + p[4] > 0.2
    assert error[2] > error[0] * 0.9


def test_a_good_player_can_return_and_a_broken_one_cannot(tmp_path):
    (tmp_path / "players").mkdir()
    world = coevolve.World(tmp_path)
    world.add("", old="plan", how="anchor", parents=[])
    other = SOURCE.replace("const kill = best", "const kill = !doll && best", 1)
    for k in range(4):
        for source in (SOURCE, other):
            places = tune.genes(source)
            moves = np.full(len(places), 0.1 * k)
            world.add(tune.build(source, places, moves), how="start", parents=[], born=0)
    world.players[8]["broken"] = "looked at a hidden set"
    world.contests = [dict(kind="players", a=a, b=0) for a in range(1, 9)]
    # Player 9 would be the best, but nobody has seen it play.
    world.add(SOURCE + "\n", how="genes", parents=[1], born=0)
    value = np.array([0.9, 0.6, 0.1, 0.55, 0.2, 0.5, 0.3, 0.45, 0.8, 0.99])
    alive = coevolve.breed_players(world, np.random.default_rng(0), value, 1)
    # Players 1 and 3 lead one kind, 6 and 4 the other. The rule player and the broken one stay out.
    assert alive[:4] == [1, 3, 6, 4]
    assert all(a > 9 for a in alive[4:])
    assert len(alive) == coevolve.ALIVE


def test_longer_code_must_win_more():
    short = "function act(s) { return 0; } // free words here"
    long = short + "\nconst unused = [" + "1, " * 1000 + "];"
    assert coevolve.size(short) == 10
    assert coevolve.size(long) - coevolve.size(short) > 2000


def test_a_new_program_gets_tuned_children_before_it_can_be_dropped(tmp_path):
    (tmp_path / "players").mkdir()
    world = coevolve.World(tmp_path)
    for k in range(6):
        world.add(
            f"function act(s) {{ return 0.{k + 1} * s.turn; }}", how="start", parents=[], born=0
        )
    weak = world.add("function act(s) { return s.turn - 0.5; }", how="model", parents=[0], born=1, written=1)  # fmt: skip
    world.contests = [dict(kind="players", a=a, b=0) for a in range(7)]
    value = np.array([0.6, 0.59, 0.58, 0.57, 0.56, 0.55, 0.1])
    alive = coevolve.breed_players(world, np.random.default_rng(0), value, 1)
    kids = [a for a in alive if world.players[a]["parents"] == [weak]]
    assert weak in alive and len(kids) == coevolve.NURSE // 2
