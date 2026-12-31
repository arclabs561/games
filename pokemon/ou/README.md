# A Gen 3 OU player that learns by playing itself

Can a network small enough for a laptop learn six-on-six Gen 3 OU from nothing but wins and losses? This folder holds the first attempt. It is exploratory: no result here is a tested claim yet.

The network has 1.2 million weights. It reads the field, the twelve Pokémon, the four moves on offer and the last 16 events, then scores each legal action and its chance of winning. Both seats of every training battle are the current network. It learns from each choice once.

## Set up

One command goes from a fresh copy of this repository to a network you trained yourself and its first matches. It needs git, curl,
uv, node 22, cargo and a C compiler, and no account:

```sh
pokemon/ou/quickstart.sh ~/ou        # everything it fetches or makes goes there
```

On an empty rented machine with 8 processors it took 4 minutes 23 seconds on 2026-12-31, two of them training. The tests that need the engine
then pass too: `GEN3AI_DIR=~/ou/gen3ai just player-test`.

It does what follows, one step at a time. The battles run in [gen3ai](https://github.com/JGoodlad/gen3ai)'s Rust port of Showdown (MIT), at the commit named in `engine.py`.

```sh
export GEN3AI_DIR=~/ou/gen3ai KAKUNA_HOME=~/ou/rivals
pokemon/ou/rivals/setup.sh engine        # gen3ai and Showdown, fetched at fixed versions and built
node pokemon/ou/teams.js SHOWDOWN_DIR "$GEN3AI_DIR/data/teams" ~/ou/teams.json
```

`SHOWDOWN_DIR` is `$GEN3AI_DIR/deps/pokemon-showdown` here and below. `teams.js` drops teams that are not legal in Gen 3 OU and sets about one in eight aside for testing.

Code, versions and commands are in git. Engines, teams, trained networks and results are not, and nor are keys. The teams are other people's, collected by gen3ai from public team lists. We have not established their license. Our strongest network is not published, so results that name it can be repeated only by training one.

## Train and test

```sh
alias torchpy='PYTHONPATH=. uv run --no-project --python 3.12 --with torch==2.9.1 --with numpy python'
torchpy -m pokemon.ou.train RUN teams.json 180
torchpy -m pokemon.ou.evaluate teams.json 500 RUN/net-00180.pt random heuristic2
```

Training writes one line a round to `RUN/log.jsonl` and saves a network every ten minutes. Run the same command with more minutes to continue. Testing plays every pair of test teams twice with the teams exchanged.

`python -m pokemon.ou.rate MATCHES.json` turns many matches into one number per player. It fits them all
together on Elo's scale, so their order does not matter, and gives each number a 95% interval. It also
reports how far the matches stray from what single numbers can say, as they would if three players beat
each other in a circle.

`sums=1` tells the network what each move would take from the opponent in play and who is faster
(`sums.py`). It has to be chosen when a run starts. A network trained for nine hours without it
could barely tell a hit that knocks out from one that just fails to, or which of two Pokémon of
similar speed moves first. Whether knowing it makes a stronger player is not known yet.

`node pokemon/ou/strange.js SHOWDOWN_DIR teams.json 8500 out.json` adds unusual legal teams to the
training list, made by changing one to six members of the teams in it. Whether training on them helps
is not known yet.

Teams guessed from replays often have Hidden Power without a type. Left alone, Showdown and the engine
play it as Dark. `node pokemon/ou/hidden.js SHOWDOWN_DIR teams.json usage.json out.json` gives each one a
type drawn from how often people use it on that species. `usage.json` is a month of
[Smogon's statistics](https://www.smogon.com/stats/), such as `2026-11/chaos/gen3ou-1500.json`.

## Play in Pokémon Showdown

`player.js` is a `localPlayers` file for `tournament_worker.js`. It needs gen3ai's reader of one
side's protocol, `live_reader`, which builds the same numbers the engine gave the network:

```sh
(cd "$GEN3AI_DIR/src/rust_sim" && cargo build --release --locked --bin live_reader)
export OU_NET=RUN/latest.pt  # OU_PYTHON names a Python with PyTorch; without it uv makes one
```

The network is sent the lines its side would read on Pokémon Showdown, its own request and its own
team. A refused choice is normal where the foe may be trapping: Showdown says so only then.

`python -m pokemon.ou.parity teams.json 200 RUN/latest.pt` plays battles in the engine, plays each
again in Showdown and compares every number at every choice. On 2026-12-30 all 28,331 choices of
200 battles were the same bit for bit, as were 3,186 with one to five Pokémon at level 50.

To ask for many moves at once, send `serve.py` a list of decisions, or use it from Python:

```python
player = serve.Player("RUN/net-00530.pt")
replies = player.choose([dict(battle="a", seat="p1", start=..., writes=...), ...])
```

Each reply has the move and the network's own estimate of its chance of winning. The fields are described at the top of `serve.py`. On 2026-12-30, on two CPU
threads of a busy laptop, it answered 236 decisions a second one at a time and 1,493 in batches of 64.
Batches of 256 were no faster.

`python -m pokemon.ou.calibrate teams.json 1000 NET.pt` checks that estimate in battles the network
plays against itself. On 2026-12-30, for the network of 530 minutes on 600 teams it had not trained on,
it was within 4 points of the actual result in every tenth of the scale. On 96 teams evolved by
another program it was too hopeful: at its first choice it expected to win 45% of 960 battles against
those human teams and won 34%. It was closer later in the battle. Against an opponent stronger or
weaker than itself the estimate would be off.

Outside what it trained on, it still plays, but how well is unmeasured:

- It learned six against six at level 100 from 638 teams. Smaller teams, level 50 and unfamiliar
  moves are all new to it, and its view still counts an opponent's team as six.
- Its turn clock runs out at turn 250, as in training.
- In one of 60 battles with Ditto, Smeargle and Shedinja the engine and Showdown themselves went
  different ways, so such moves were not learned exactly as Showdown plays them.

## Play against Kakuna and others

[`rivals/`](rivals/README.md) sets up 54 outside players and plays any of them from one list. For Kakuna alone:

[Kakuna](https://github.com/UT-Austin-RPL/metamon) is Metamon's strongest public player, with 142.8
million weights. `versus.py` plays it in Showdown's `gen3ou` format on the test teams:

```sh
pokemon/ou/rivals/setup.sh metamon   # into KAKUNA_HOME
export KAKUNA_DEVICE=mps             # on a Mac, see ../kakuna_server.py
torchpy -m pokemon.ou.versus teams.json 500 RUN/net-00360.pt KAKUNA_CODE rows.jsonl 8
```

`KAKUNA_CODE` is a folder with an `outside_player.js` and a `kakuna_server.py`, such as `pokemon`.

## Training on a rented GPU

`job.py` runs the trainer on Hugging Face Jobs. It builds the engine there, and saves progress to a
private dataset every ten minutes, so a job started again with the same `RUN` continues. Put
`pokemon/__init__.py`, `pokemon/ou/*.py` and `teams.json` in a folder, then:

```sh
uvx hf upload YOU/DATASET FOLDER ou/v1 --repo-type dataset --private
uvx hf jobs run --detach --flavor a10g-large --timeout 25m --secrets HF_TOKEN \
  -e DATASET=YOU/DATASET -e INPUT=v1 -e RUN=NAME -e NEW=1 -e MINUTES=5 -v hf://datasets/YOU/DATASET:/data \
  rust:1-bookworm bash -c 'apt-get -qq update && apt-get -qq install -y python3-pip >/dev/null &&
    pip install -q --break-system-packages uv && uv run -q /data/ou/v1/pokemon/ou/job.py battles=4096 threads=12'
```

`pod/` does the same on a machine rented from RunPod by the hour, for several runs that differ in one setting and their matches. `pod/run.py`
describes the plan file:

```sh
export RUNPOD_KEY_REF=op://VAULT/ITEM/credential STATE=~/rented   # the key stays in 1Password
pokemon/ou/pod/rent.sh NAME 150 1.45 FOLDER 15                    # stops by itself after 150 minutes
pokemon/ou/pod/fetch.sh OUT                                       # results home every five minutes
```

There a round of the setting below took 7.4 to 8.4 seconds on an RTX 5090 at $1.39 an hour on 2026-12-31, against 9.7 on the rtx-pro-6000.

Measured on 2026-12-30 with `battles=4096 minibatch=4096`, over 4 minutes of training each:

| Machine | Threads | Dollars an hour | Decisions a second | Million decisions a dollar |
|---|---|---|---|---|
| rtx-pro-6000 | 23 | 2.75 | 24,059 | 31 |
| a10g-large | 12 | 1.50 | 11,442 | 27 |
| l40sx1 | 8 | 1.80 | 11,079 | 22 |
