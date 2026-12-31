# SPDX-License-Identifier: GPL-3.0-only
"""Foul Play as a rival. Its connection to Showdown is replaced by our pipe and two lookups are mended; the rest runs unchanged.

python foulplay_server.py HOME TO FROM cpu   (as outside_player.js starts it, in Foul Play's own environment)
python foulplay_server.py fetch              (gets its usage data, before many run at once)

Foul Play (github.com/pmariglia/foul-play) is GPL-3.0 and is fetched by setup.sh. None of its code is in this repository.
This file runs inside it, so this file alone is under the same license and not the MIT license of the rest.
FP_WORLDS guesses of the hidden team are searched at once, each for FP_MS milliseconds on a core of its own.
With FP_SEARCH=safest each search is poke-engine's other one, expectiminimax, and votes for the action whose
worst case is best. That needs an operating system that forks, so Linux.
"""

import asyncio
import json
import logging
import os
import random
import sys
from importlib import import_module
from types import SimpleNamespace
from typing import Any

fetching = sys.argv[1] == "fetch"
if not fetching:
    source, sink = open(sys.argv[2]), open(sys.argv[3], "w")
    sys.stdout = sys.stderr
config = import_module("fp.config")
normalize_name = import_module("fp.battle.helpers").normalize_name
apply_mods = import_module("fp.data.mods.apply_mods").apply_mods
pokemon_battle = import_module("fp.run_battle").pokemon_battle
C = config.FoulPlayConfig
C.username, C.pokemon_format, C.smogon_stats, C.log_to_file = "foulplay", "gen3ou", None, False
C.save_replay = config.SaveReplay.never
C.search_time_ms, C.parallelism = int(os.environ["FP_MS"]), int(os.environ["FP_WORLDS"])
C.search_threads = 1
# Two of its lookups stop with an error at a Pokemon that is missing from its usage data (rare ones on our teams).
# Here they find nothing instead.
battles: Any = import_module("fp.search.standard_battles")
Sets = import_module("fp.data.sets.smogon").SmogonSets
rates, likelihood = Sets.move_usage_rates, battles.predict_team_likelihood


def move_usage_rates(self, pkmn):
    try:
        return rates(self, pkmn)
    except AttributeError:
        return []


def predict_team_likelihood(revealed, counts):
    known = [p for p in revealed if p in counts]
    if known:
        return likelihood(known, counts)
    # Nothing to go by: the commonest first.
    rest = ((p, c[battles.RAW_COUNT]) for p, c in counts.items() if p not in revealed)
    return dict(sorted(rest, key=lambda x: -x[1]))


Sets.move_usage_rates, battles.predict_team_likelihood = move_usage_rates, predict_team_likelihood


def safest(rows: int, columns: int, matrix: list) -> int:
    """The row whose worst value is best. A row that the search gave up has None in it: it was already worse.

    poke-engine's own get_safest_move looks at the first value only.
    """
    values = [matrix[i * columns : (i + 1) * columns] for i in range(rows)]
    worst = [float("-inf") if None in v else min(v) for v in values]
    return worst.index(max(worst))


def minimax(state, duration_ms, threads=1):
    engine: Any = import_module("poke_engine")
    r = engine.iterative_deepening_expectiminimax(state, duration_ms)
    best = safest(len(r.side_one), len(r.side_two), r.matrix)
    votes = [
        SimpleNamespace(move_choice=m, visits=int(i == best), total_score=0.0)
        for i, m in enumerate(r.side_one)
    ]
    votes = [v for v in votes if v.visits]
    return SimpleNamespace(side_one=votes, side_two=[], total_visits=1)


if os.environ.get("FP_SEARCH") == "safest":
    searching: Any = import_module("fp.search.main")
    searching.monte_carlo_tree_search = minimax
logging.basicConfig(level=logging.WARNING, stream=sys.stderr)
apply_mods(C.format_spec)
TAG = ">battle-gen3ou-1\n"


class Client:
    def __init__(self):
        self.inbox, self.out = asyncio.Queue(), asyncio.Queue()

    async def receive_message(self):
        return await self.inbox.get()

    async def send_message(self, room, messages):
        if messages[0].startswith(("/choose ", "/switch ")):
            await self.out.put(messages[0].removeprefix("/choose ").removeprefix("/"))


async def answer(client, task):
    reply = asyncio.ensure_future(client.out.get())
    await asyncio.wait({reply, task}, return_when=asyncio.FIRST_COMPLETED)
    if reply.done():
        return reply.result()
    task.result()
    raise RuntimeError("It left the battle")


async def stop(task):
    task.cancel()
    try:
        await task
    except asyncio.CancelledError:
        pass


def packed(p):
    evs = {s: p["evs"].get(s, 0) for s in ("hp", "atk", "def", "spa", "spd", "spe")}
    nature = normalize_name(p["nature"] or "serious")
    return dict(species=normalize_name(p["species"]), nature=nature, evs=evs)


async def main():
    client = task = None
    for text in source:
        q = json.loads(text)
        lines = [x for x in q["lines"] if not x.startswith("|player|")]
        if start := q["start"]:
            if task:
                await stop(task)
            random.seed(start["seed"])
            client, foe = Client(), {"p1": "p2", "p2": "p1"}[start["me"]]
            team = [packed(p) for p in start["team"]]
            task = asyncio.ensure_future(pokemon_battle(client, "gen3ou", team))
            client.inbox.put_nowait(TAG + "|init|battle\n|title|foulplay vs. rival\n")
            client.inbox.put_nowait(TAG + f"|player|{foe}|rival|1|\n")
        assert client and task
        # Showdown sends what happened and then the question.
        if lines:
            client.inbox.put_nowait(TAG + "\n".join(lines))
        client.inbox.put_nowait(TAG + "|request|" + json.dumps(q["request"] | {"rqid": 1}))
        sink.write(json.dumps({"choice": await answer(client, task)}) + "\n")
        sink.flush()


def fetch():
    mode = import_module("fp.modes").battle_mode
    form = import_module("fp.format_spec").FormatSpec.from_format_string("gen3ou")
    apply_mods(form)
    m = mode(form.battle_type)
    m.smogon_sets.initialize(form, {"tyranitar"})
    m.team_datasets.initialize(form, {"tyranitar"})
    print("Foul Play knows", len(m.smogon_sets.all_pkmn_counts), "species")


if __name__ == "__main__":
    fetch() if fetching else asyncio.run(main())
