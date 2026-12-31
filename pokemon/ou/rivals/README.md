# Rivals: other people's Gen 3 OU players against ours

A player that only meets itself can look strong and have a hole that anyone else would find. This folder
sets up players from outside, plays our network against each in Showdown's own `gen3ou`, and
leaves results that `pokemon.ou.rate` turns into one scale.

| Kind | What it is | How many | From |
|---|---|---|---|
| `metamon` | Trained networks that read the whole battle so far, some trained on human battles only | 30 | [Metamon](https://github.com/UT-Austin-RPL/metamon), MIT |
| `rules` | Hand-written rules, and three small networks that copy people | 16 | Metamon's baselines, MIT |
| `foulplay` | Searches with guesses of the hidden team | 2 thinking times, and its engine's other search | [Foul Play](https://github.com/pmariglia/foul-play), GPL-3.0 |
| `birch` | Magpie, a small network trained by self-play that also searches, and the same network without its search | 2 | [Birch](https://github.com/pokemon-labs/birch), no license |
| `hand` | `hand.js`: looks one turn ahead over both sides' actions, in five styles | 5 | this repository |

`rivals.json` names them all. The rule-based players of our own training engine are in `../evaluate.py`.
Metamon also publishes networks for Gen 1 only. They are left out.

Foul Play is under the GPL. `foulplay_server.py` runs inside it and is therefore under GPL-3.0 too, unlike the rest of this repository.

Birch's authors published its source and one network without a license, so nobody else has the right to copy or pass them on.
Nothing of theirs is here. `setup.sh birch` fetches both from their own pages, and only when you ask for it. Whether you
may is between you and them. We use it for private matches and publish neither its files nor anything made from them.

## What is here and what is fetched

The code, the versions of everything it needs and the commands are in git. These are not, and each has one source:

| Not in git | Comes from |
|---|---|
| Showdown, gen3ai's engine, Metamon, Foul Play, Birch | `setup.sh`, each at a fixed commit |
| Metamon's weights | Hugging Face at the revision in `rivals.json`, fetched before a rival's first match |
| Birch's network | its release page, checked against the sum in `birch_weights.py` |
| Foul Play's usage data | its own server, fetched by Foul Play. It changes every month, so its strength may too |
| Teams | `../teams.js` and `../hidden.js` make `TEAMS.json` from gen3ai's lists |
| Our networks | `../train.py` |

## Play

```sh
export GEN3AI_DIR=~/rivals/gen3ai KAKUNA_HOME=~/rivals
pokemon/ou/rivals/setup.sh engine metamon foulplay
torchpy -m pokemon.ou.rivals.play TEAMS.json NET.pt 0,1 100 8 GymLeader Kadabra4   # 2 blocks of 100 pairs, 8 at once
```

`torchpy` is defined in `../README.md`. A block is always the same teams, dice and seats, so the same block against two rivals, or
by two networks, can be compared battle by battle. Teams are exchanged within a pair.

In place of `NET.pt` the name of a rival makes two of them meet. That is the way to learn how strong they are apart from us: a player that has met nobody
but our network has a rating that only repeats that one result.

On rented machines, one for each group of names, with committed code only (`0/1` in place of `0,1` gives each block a machine of its own):

```sh
python -m pokemon.ou.rivals.launch --most 1 OUT DATASET ou/teams.json runs/net.pt 0,1 100 8 Abra,Kadabra GymLeader,Grunt
python -m pokemon.ou.rivals.launch results OUT > matches.json
python -m pokemon.ou.rate matches.json Kakuna
```

## Read the results with care

- Our network takes its likeliest move. Metamon's networks draw from their odds, as their authors run them. `KakunaEnsemble` never draws.
- A battle that a rival cannot finish is left out with its pair and counted as `stopped`. Many of them would favour one side.
- `hand.js` had its weights written by hand, except `tuned`, which `tune.js` evolved against the others.

## Add one

A program in another language: write a server that reads one JSON line for each decision and answers `{"choice": "move 1"}`,
as `rules_server.py` does in 50 lines, then name it in `rivals.json` and in `play.py`. A JavaScript player: export
`player({seed})`, as `hand.js` does. It must be told only what its side would read on Showdown; `../../outside_player.js` sees to that.
