"""Does each player learn only what the clue can convey?"""

import json
from collections import Counter, defaultdict
from fractions import Fraction

from hanabi.humans import GAMES_FILE, read_games
from hanabi.information import InfoTeam, play_info_game
from hanabi.matched import (
    OUT,
    LiteralTeam,
    Record,
    analyze,
    gap_by_weight,
    h5,
    retained,
    run,
    visible,
)
from hanabi.rules import Rules, card_name, full_deck, hint, new_game, play, seeded_deck, step


def test_each_partition_fits_the_available_signals():
    for n in range(2, 6):
        team = InfoTeam(Rules(players=n))
        # Labels depend only on the counts of live and dead values.
        for count in range(1, 26):
            for dead in range(count + 1):
                part = team.partition((1 << count) - 1, (1 << dead) - 1)
                assert set(part) == set(range(count))
                assert set(part.values()) <= set(range(2 * (n - 1)))
                if dead:
                    assert {v for v, label in part.items() if label == 0} == set(range(dead))


def opening(prefix):
    rules = Rules()
    deck = full_deck(rules)
    by_name = {card_name(c, rules): c for c in deck}
    first = [by_name[name] for name in prefix.split()]
    for card in first:
        deck.remove(card)
    return new_game(rules, first + deck)


def test_oldest_card_cannot_be_decoded_from_the_same_rank_clue():
    # After playing R1 there are 24 live faces. A block size of 13 used to
    # split them into classes 1 and 2. Both 2 and the dead class 0 sent rank.
    clues = []
    for oldest, future in (("R1", "W5"), ("W5", "R1")):
        state = opening(f"R1 {oldest} Y2 B2 G3 R2 G2 B1 W2 Y3 R4 {future}")
        team = InfoTeam(state.rules, hansim=False)
        team.start(visible(state))
        before = visible(state)
        team.observe(before, step(state, play(0)), None)
        before = visible(state)
        assert team.encode(1, 0, before) == hint(0, "rank", 4)
        c, part = team.hand_values(before, 1)[0]
        assert c == 0 and len(part) == 25
        clue = team.choose(before)
        clues.append(clue)
        team.observe(before, step(state, clue), {0: (c, part)})
        assert team.pub[0][0] & (1 << state.hands[0][0])
    assert clues == [hint(0, "rank", 4), hint(0, "color", 0)]


def test_same_message_can_mark_two_playable_cards():
    state = opening("R2 Y2 B2 G3 W2 R1 Y1 G3 W4 B4")
    original, variant = InfoTeam(state.rules), LiteralTeam(state.rules)
    for team in (original, variant):
        team.start(visible(state))
    a, b = (team.choose(visible(state)) for team in (original, variant))
    assert a == hint(1, "rank", 4) and b == hint(1, "rank", 1)
    assert original.decode(0, a) == variant.decode(0, b)
    before = visible(state)
    event = step(state, b)
    assert event.touched == (0, 1)
    variant.observe(before, event, variant.hand_values(before, 0))
    assert variant.choose(visible(state)) == play(0)


def test_masking_the_draws_and_acting_hand_preserves_play():
    for n in range(2, 6):
        rules = Rules(players=n)
        for seed in range(5):
            deck = seeded_deck(rules, seed)
            expected = play_info_game(rules, deck, hansim=False)
            assert run(tuple(deck), rules, InfoTeam) == (
                expected.score,
                0,
                rules.lives - expected.lives,
            )
            assert run(tuple(deck), rules, LiteralTeam)[2] == 0


def test_paired_scores_use_one_vote_per_distinct_deck():
    summary = json.loads((OUT / "matched.json").read_text())
    rows = json.loads((OUT / "matched-rows.json").read_text())
    games = read_games(OUT / GAMES_FILE)
    for n in ("2", "3"):
        by_id = {g["game_id"]: g for g in games if g["players"] == int(n)}
        assert Counter(r[0] for r in rows[n]) == Counter(by_id.keys())
        paired = []
        for game, deck, val, literal, changes, a, b in rows[n]:
            g = by_id[game]
            paired.append(
                Record(
                    game,
                    deck,
                    val,
                    g["score"],
                    g["ceiling_low"],
                    g["info_score"],
                    literal,
                    changes,
                    a,
                    b,
                    int(g["ended"]),
                )
            )
        index = {r.game: r for r in paired}
        assert all(index[r.deck].deck == r.deck for r in paired)
        assert analyze(paired) == summary["players"][n]
        assert all(r.baseline_strikes == r.literal_strikes == 0 for r in paired)
        if n == "2":
            assert index[11673].deck == index[9678].deck
            assert (index[11673].human, index[9678].human) == (23, 25)
            assert [d["turn"] for d in by_id[11673]["drops"]] == [24, 24]
    two, three = (summary["players"][n] for n in ("2", "3"))
    witness = two["other_record_perfect_at_23"]
    total = two["games_at_23"]
    opening = (OUT.parent / "README.md").read_text().split("\n\n")[1]
    assert f"{total} two-player games ended on 23" in opening
    assert f"In {witness} cases [people made 25 on the same cards](results/matched.md)" in opening
    assert two["human_per_game"] > three["human_per_game"]
    assert two["human_per_deck"] < three["human_per_deck"]
    assert h5() == summary["h5"]


def test_only_four_orders_gain_the_ticket_that_reverses_the_lead():
    rows = json.loads((OUT / "matched-rows.json").read_text())
    scores = {(g["players"], g["game_id"]): g["score"] for g in read_games(OUT / GAMES_FILE)}
    averages = {}
    for n in (2, 3):
        groups = defaultdict(list)
        for game, order, *_ in rows[str(n)]:
            groups[order].append(scores[n, game])
        tickets = [(len(v), Fraction(sum(v), len(v))) for v in groups.values()]
        if n == 2:
            assert max(count for count, _ in tickets) == 28
        else:
            assert sorted(count for count, _ in tickets if count >= 30) == [37, 43, 56, 65]
            extra = sum(value for count, value in tickets if count >= 30) / 4
            assert round(float(extra), 2) == 21.81
        for limit in range(1, 66):
            total = sum(min(limit, count) * value for count, value in tickets)
            averages[n, limit] = total / sum(min(limit, count) for count, _ in tickets)
    for limit in range(1, 66):
        difference = averages[3, limit] - averages[2, limit]
        assert difference > 0 if limit <= 29 else difference < 0
    for n, limit, rounded in ((2, 29, "23.368"), (3, 29, "23.370"), (3, 30, "23.365")):
        assert f"{float(averages[n, limit]):.3f}" == rounded


def test_gap_weights_average_each_orders_scores_before_taking_the_ratio():
    a = Record(1, 1, 0, 23, 24, 20, 21, 0, 0, 0, 1)
    b = a._replace(game=2, deck=2, human=20, ceiling=25)
    result = gap_by_weight([a] * 5 + [a._replace(human=24)] * 5 + [b])
    assert result["game"] == {
        "forced_points": 10.0,
        "missing_points": 20.0,
        "forced_share": 0.5,
    }
    assert result["order"] == {
        "forced_points": 1.0,
        "missing_points": 6.5,
        "forced_share": 2 / 13,
    }
    assert gap_by_weight([a._replace(human=25, ceiling=25)])["order"]["forced_share"] is None


def test_recorded_deals_cross_one_percent_when_each_order_counts_once():
    rows = retained()
    assert len(rows[2]) == 1858 and len(rows[3]) == 1221
    assert sum(not r.ended for r in rows[2]) == 341
    assert sum(not r.ended for r in rows[3]) == 321
    summary = json.loads((OUT / "matched.json").read_text())
    for players in (2, 3):
        assert gap_by_weight(rows[players]) == summary["players"][str(players)]["gap_by_weight"]
    two = gap_by_weight(rows[2])
    assert two["game"]["forced_points"] == 24
    assert two["game"]["missing_points"] == 3032
    assert two["order"]["forced_points"] == 20
    assert two["order"]["missing_points"] == float(Fraction(4792152887, 2762760))
    assert two["game"]["forced_share"] < 0.01 < two["order"]["forced_share"]
    assert gap_by_weight(rows[3])["order"]["forced_share"] == 0
