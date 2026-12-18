"""Same decks, different clues. Run with the four public files from humans_data.

    uv run python -m hanabi.matched PATH_TO_AH2AC2

Keep one derived row per game. The first ID within each group identifies a shared
deck without publishing any cards or actions. No deals or players are filtered.
"""

import argparse
import hashlib
import json
from collections import defaultdict
from dataclasses import replace
from fractions import Fraction
from functools import cache
from math import prod
from pathlib import Path
from statistics import mean, stdev
from typing import NamedTuple

from hanabi.humans import GAMES_FILE, bootstrap, reachable, read_games, states_of, summary_of
from hanabi.humans_data import FILES, REVISION, load, replay
from hanabi.information import InfoTeam
from hanabi.rules import (
    Action,
    Rules,
    State,
    color_of,
    legal,
    make_card,
    new_game,
    rank_of,
    seeded_deck,
    step,
)

OUT = Path(__file__).parent / "results"


@cache
def mask_for(rules: Rules, attr: str, value: int) -> int:
    read = rank_of if attr == "rank" else color_of
    return sum(1 << i for i in range(rules.max_score) if read(i, rules) == value)


class LiteralTeam(InfoTeam):
    """Keep the recipient and clue kind. Choose its value for its literal effect."""

    def encode(self, giver: int, number: int, state: State) -> Action:
        original = super().encode(giver, number, state)
        hand = state.hands[original.target]
        public = self.pub[original.target][: len(hand)]
        _, playable = self.board_masks(state.board)
        read = rank_of if original.attr == "rank" else color_of
        values = [read(card, self.rules) for card in hand]

        def priority(value: int) -> tuple[int, int, bool]:
            mask = mask_for(self.rules, original.attr, value)
            # A clue also rules out this value on every untouched card.
            after = [
                m & (mask if v == value else ~mask) for m, v in zip(public, values, strict=True)
            ]
            assert all(after)
            certain = sum(m & ~playable == 0 for m in after)
            return certain, -prod(m.bit_count() for m in after), value == original.value

        return original._replace(value=max(dict.fromkeys(values), key=priority))


def visible(state: State) -> State:
    """Remove the acting hand and every draw identity before a strategy chooses."""
    hands = [list(h) for h in state.hands]
    hands[state.current] = [-1] * len(hands[state.current])
    return replace(state, hands=hands, deck=[-1] * len(state.deck))


def run(deck: tuple[int, ...], rules: Rules, policy: type[InfoTeam]) -> tuple[int, int, int]:
    """Check every move and hint. No reply limit, substitute moves or hidden-card advice."""
    state = new_game(rules, list(deck))
    team = policy(rules, cheat=False, hansim=False)
    team.start(visible(state))
    changes = 0
    while not state.over:
        before = visible(state)
        action = team.choose(before)
        assert legal(state, action)
        values = None
        if action.kind == "hint":
            giver = state.current
            number = team.decode(giver, action)
            changes += action != InfoTeam.encode(team, giver, number, before)
            values = team.hand_values(before, giver)
            # Each receiver can subtract all OTHER visible recipients' classes.
            for p, (c, partition) in values.items():
                known = sum(part[before.hands[q][i]] for q, (i, part) in values.items() if q != p)
                assert (number - known) % team.hats == partition[before.hands[p][c]]
        event = step(state, action)
        team.observe(before, event, values)
    return state.score, changes, rules.lives - state.lives


class Record(NamedTuple):
    game: int
    deck: int  # first game with this complete deck order, within player count
    validation: int
    human: int
    ceiling: int
    baseline: int
    literal: int
    changed_hints: int
    baseline_strikes: int
    literal_strikes: int
    ended: int


def collect(folder: Path, players: int) -> list[Record]:
    games = load(folder, players)
    original = [json.loads(s) for s in (OUT / "humans-games.jsonl").read_text().splitlines()]
    old = {r["game_id"]: r for r in original if r["players"] == players}
    assert len(old) == len(games) and set(old) == {g.game_id for g in games}
    rules = Rules(players=players)
    scores = {}
    seen = set()
    rows = []
    for game in games:
        assert (game.deck, game.actions) not in seen
        seen.add((game.deck, game.actions))
        end = replay(game)
        prev = old[game.game_id]
        assert end.score == game.score == prev["score"]
        assert end.over == prev["ended"]
        if not end.over:
            # The legacy field holds reachable(score + 1). False certifies the stop.
            assert prev["no_points_left"] is False
        if players == 2 and game.game_id == 11673:
            states = states_of(game)
            four = make_card(0, 4, rules)
            assert [
                i
                for i, (a, b) in enumerate(zip(states[:-1], states[1:], strict=True), 1)
                if b.discards.count(four) > a.discards.count(four)
            ] == [7, 24]
            assert states[6].lives == states[7].lives
            assert states[24].lives == states[23].lives - 1
            assert states[24].board[0] < 4
            assert reachable(rules, game.deck, 25, states[23])
            assert reachable(rules, game.deck, 24, states[24]) is False
        assert prev["ceiling_low"] == prev["ceiling_high"]
        if game.deck not in scores:
            baseline, _, lost = run(game.deck, rules, InfoTeam)
            variant, changed, strikes = run(game.deck, rules, LiteralTeam)
            scores[game.deck] = (game.game_id, baseline, variant, changed, lost, strikes)
        first, baseline, variant, changed, lost, strikes = scores[game.deck]
        assert max(baseline, variant) <= prev["ceiling_low"]
        rows.append(
            Record(
                game.game_id,
                first,
                int(game.source == FILES[players][1]),
                game.score,
                prev["ceiling_low"],
                baseline,
                variant,
                changed,
                lost,
                strikes,
                int(end.over),
            )
        )
    return rows


def paired(deltas: list[float]) -> dict:
    return {"mean": mean(deltas), "sd": stdev(deltas), "interval": list(bootstrap(deltas))}


def gap_by_weight(rows: list[Record]) -> dict:
    """Count missing points with one vote per recorded game or per distinct order."""
    groups = defaultdict(list)
    for row in rows:
        assert row.human <= row.ceiling <= 25
        groups[row.deck].append(row)
    for group in groups.values():
        assert len({row.ceiling for row in group}) == 1
    out = {}
    for unit in ("game", "order"):
        forced = total = Fraction(0)
        for group in groups.values():
            weight = Fraction(1, len(group)) if unit == "order" else Fraction(1)
            forced += weight * sum(25 - row.ceiling for row in group)
            total += weight * sum(25 - row.human for row in group)
        out[unit] = {
            "forced_points": float(forced),
            "missing_points": float(total),
            "forced_share": float(forced / total) if total else None,
        }
    return out


def retained() -> dict[int, list[Record]]:
    """Join the committed scores and order IDs without rerunning the game or solver."""
    human = {(r["players"], r["game_id"]): r for r in read_games(OUT / GAMES_FILE)}
    saved = json.loads((OUT / "matched-rows.json").read_text())
    out = {}
    seen = set()
    for players, rows in saved.items():
        n = int(players)
        out[n] = []
        for game, deck, val, literal, changes, a, b in rows:
            key = (n, game)
            assert key not in seen
            seen.add(key)
            r = human[key]
            assert r["ceiling_low"] == r["ceiling_high"]
            assert r["ended"] or r["no_points_left"] is False
            out[n].append(
                Record(
                    game,
                    deck,
                    val,
                    r["score"],
                    r["ceiling_low"],
                    r["info_score"],
                    literal,
                    changes,
                    a,
                    b,
                    int(r["ended"]),
                )
            )
    assert seen == set(human)
    return out


def analyze(rows: list[Record]) -> dict:
    groups = defaultdict(list)
    for r in rows:
        groups[r.deck].append(r)
    unique = [g[0] for g in groups.values()]
    for games in groups.values():
        assert len({(g.baseline, g.literal, g.ceiling, g.validation) for g in games}) == 1
    scores23 = [r for r in rows if r.human == 23]
    same = [r for r in scores23 if len(groups[r.deck]) > 1]
    better = [r for r in same if max(x.human for x in groups[r.deck]) == 25]
    delta = [float(g.literal - g.baseline) for g in unique]
    valid = [float(g.literal - g.baseline) for g in unique if g.validation]
    most = max(groups.values(), key=len)
    return {
        "games": len(rows),
        "gap_by_weight": gap_by_weight(rows),
        "most_replayed": {
            "first_id": most[0].deck,
            "human_mean": mean(g.human for g in most),
            "perfect": sum(g.human == 25 for g in most),
        },
        "below_25_ceiling_decks": sum(g.ceiling < 25 for g in unique),
        "human_validation_mean": mean(g.human for g in rows if g.validation),
        "human_training_per_game": mean(g.human for g in rows if not g.validation),
        "human_training_per_deck": mean(
            mean(g.human for g in group) for group in groups.values() if not group[0].validation
        ),
        "distinct_decks": len(groups),
        "most_games_on_one_deck": max(map(len, groups.values())),
        "repeated_decks": sum(len(g) > 1 for g in groups.values()),
        "different_human_scores": sum(
            len({g.human for g in games}) > 1 for games in groups.values()
        ),
        "training_decks": len(unique) - len(valid),
        "validation_decks": len(valid),
        "validation_games": sum(r.validation for r in rows),
        "human_histories_stopping_early": sum(1 - r.ended for r in rows),
        "games_at_23": len(scores23),
        "distinct_decks_at_23": len({g.deck for g in scores23}),
        "ceiling_25_at_23": sum(r.ceiling == 25 for r in scores23),
        "other_record_at_23": len(same),
        "other_record_perfect_at_23": len(better),
        "distinct_decks_at_23_and_25": len({r.deck for r in better}),
        "literal_perfect_at_23": sum(r.literal == 25 for r in scores23),
        "human_per_deck": mean(mean(r.human for r in games) for games in groups.values()),
        "human_per_game": mean(r.human for r in rows),
        "baseline_per_game": mean(r.baseline for r in rows),
        "literal_per_game": mean(r.literal for r in rows),
        "baseline_per_deck": mean(r.baseline for r in unique),
        "literal_per_deck": mean(r.literal for r in unique),
        "baseline_perfect_decks": sum(r.baseline == 25 for r in unique),
        "literal_perfect_decks": sum(r.literal == 25 for r in unique),
        "baseline_strikes": sum(r.baseline_strikes for r in unique),
        "literal_strikes": sum(r.literal_strikes for r in unique),
        "better": sum(d > 0 for d in delta),
        "same": delta.count(0),
        "worse": sum(d < 0 for d in delta),
        "paired_per_deck": paired(delta),
        "paired_validation": paired(valid),
    }


def h5() -> dict:
    """Recompute the comparator on the original seeds. Never request new model replies."""
    archive = json.loads((OUT / "h5.json").read_text())
    deals = archive["deals"]
    assert [d["seed"] for d in deals] == list(range(30))
    rules = Rules(players=3)
    baseline = [run(tuple(seeded_deck(rules, d["seed"])), rules, InfoTeam)[0] for d in deals]
    return {
        "source": "40e5dec8cffa0c999753c511b97d79797ec4bd82",
        "baseline_by_seed": baseline,
        "baseline_mean": mean(baseline),
        "model_mean": mean(d["score"] for d in deals),
        "reference_wins": sum(a > d["score"] for a, d in zip(baseline, deals, strict=True)),
        "reference_minus_model": paired(
            [float(a - d["score"]) for a, d in zip(baseline, deals, strict=True)]
        ),
        "zero_scores": sum(d["lives_lost"] == 3 for d in deals),
        "calls": sum(d["calls"] for d in deals),
        "truncated": sum(d["truncated"] for d in deals),
        "fallbacks": sum(d["fallbacks"] for d in deals),
        "fallback_strikes": sum(d["behavior"]["lives_lost_by_fallbacks"] for d in deals),
        "chosen_strikes": sum(d["behavior"]["lives_lost_by_model"] for d in deals),
    }


def write(folder: Path, by_players: dict[int, list[Record]]) -> None:
    summary = {
        "source": "ah2ac2/datasets",
        "revision": REVISION,
        "sha256": {
            f: hashlib.sha256((folder / f).read_bytes()).hexdigest()
            for files in FILES.values()
            for f in files
        },
        "intervals": "95% percentile bootstrap of paired differences, 10000 samples, seed 0",
        "players": {str(n): analyze(rows) for n, rows in by_players.items()},
        "h5": h5(),
    }
    prior = (
        json.loads((OUT / "matched.json").read_text())
        if (OUT / "matched.json").exists()
        else summary
    )
    if prior["revision"] == REVISION and prior["sha256"] != summary["sha256"]:
        raise ValueError("Input files differ from the recorded AH2AC2 revision")
    # Keep one canonical set of human scores and ceilings. Refresh only the
    # reference policy score in each row, preserving the original search records.
    records = read_games(OUT / GAMES_FILE)
    data = {(n, r.game): r for n, rows in by_players.items() for r in rows}
    assert len(records) == len(data)
    for item in records:
        row = data[item["players"], item["game_id"]]
        assert row.human == item["score"] and row.ceiling == item["ceiling_low"]
        item["info_score"] = row.baseline
    human_summary = summary_of(records)
    # Indices into the public rows make the pairing checkable without storing decks.
    columns = {
        str(n): [
            [
                r.game,
                r.deck,
                r.validation,
                r.literal,
                r.changed_hints,
                r.baseline_strikes,
                r.literal_strikes,
            ]
            for r in rows
        ]
        for n, rows in by_players.items()
    }
    (OUT / "matched-rows.json").write_text(json.dumps(columns, separators=(",", ":")) + "\n")
    (OUT / GAMES_FILE).write_text(
        "".join(json.dumps(r, separators=(",", ":"), sort_keys=True) + "\n" for r in records)
    )
    (OUT / "humans.json").write_text(json.dumps(human_summary, indent=1) + "\n")
    (OUT / "matched.json").write_text(json.dumps(summary, indent=1) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("folder", nargs="?", type=Path)
    source.add_argument("--retained", action="store_true", help="print the saved-record comparison")
    args = parser.parse_args()
    if args.retained:
        print(json.dumps({n: analyze(rows) for n, rows in retained().items()}, indent=1))
    else:
        write(args.folder, {n: collect(args.folder, n) for n in (2, 3)})
