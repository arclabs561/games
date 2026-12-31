"""One of Metamon's rule-based players, or its small copies of human players, as a rival.

python rules_server.py HOME TO FROM cpu   (as outside_player.js starts it, in Metamon's own environment)
RULES_NAME is a class of metamon.baselines. It sees the battle through poke-env, as in Metamon's own tests.
"""

import json
import logging
import os
import random
import sys
from importlib import import_module
from pathlib import Path

os.environ.setdefault("METAMON_CACHE_DIR", str(Path(sys.argv[1], "cache")))
# The small networks compile themselves otherwise, once for every worker.
os.environ["TORCHDYNAMO_DISABLE"] = "1"
source, sink = open(sys.argv[2]), open(sys.argv[3], "w")
sys.stdout = sys.stderr
torch, baselines = import_module("torch"), import_module("metamon.baselines")
Battle = import_module("poke_env.environment").Battle
Account = import_module("poke_env").AccountConfiguration
torch.set_num_threads(1)
# As poke-env's own player does. "bigerror" warns that a battle has gone on for long.
IGNORED = ("t:", "expire", "uhtmlchange", "bigerror", "win", "tie")
player = battle = None
for text in source:
    q = json.loads(text)
    if start := q["start"]:
        random.seed(start["seed"])
        torch.manual_seed(start["seed"])
        # A new one each time: many draw their habits when they are made.
        player = baselines.get_baseline(os.environ["RULES_NAME"])(
            account_configuration=Account(start["me"], None),
            battle_format="gen3ou",
            start_listening=False,
        )
        battle = Battle("battle-gen3ou-1", start["me"], logging.getLogger("battle"), 3)
    assert player and battle
    for line in q["lines"]:
        parts = line.split("|")
        if len(parts) > 1 and parts[1] not in IGNORED:
            battle.parse_message(parts)
    battle.parse_request(q["request"])
    order = player.choose_move(battle).message
    sink.write(json.dumps({"choice": order.removeprefix("/choose ")}) + "\n")
    sink.flush()
