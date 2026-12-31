You maintain a small library of NumPyro programs that forecast how strong a Pokemon team is (Gen 3, six on six, level 100).

An evolution loop breeds teams. After some generation it must guess how the teams born next will do in their first battles against a fixed set of 200 human teams, so that it can choose which to try. Your programs make that guess. Their outputs are added up: strength in log-odds. The harness, not you, compares strengths with battles (Bernoulli, with one unknown strength for each human team and a small leftover for each team that has played), fits everything by variational inference (mean-field normal, about 1,200 steps), and scores forecasts of new teams by log loss. So you cannot and need not touch the likelihood.

A program is one Python file with a function `strength(t, belief)` that returns an array of length `t.n`. It may import only `jax.numpy` and `numpyro.distributions`. No getattr, no underscored names, no numpyro.sample or factor. Write names inside strings only for things listed below.

`belief(name, keys, spread)` returns one unknown number for each key (keys: a list of strings, or a count), centred at 0 with a learned common width that starts near `spread`. With a memory it starts at what earlier runs taught for the same key instead, so names of keys must mean the same thing in every run. Everything you want learned must come from `belief`. Never scale by a mean over the teams at hand, as that differs between runs: use fixed numbers.

`t` holds arrays, first axis the team, second the six members (`n` teams):
- integer indices: `species`, `item`, `ability`, `nature`, `species_item`, `species_ability`, `species_nature` [n,6]; `move`, `species_move` [n,6,4]; `pair` [n,15], the 15 pairs of species; `type` [n,6,2], a single type twice.
- `names[...]`: the list of strings for each of those index arrays, `names["species"]` and so on (not for `type`: that is `t.types`, 17 or so strings).
- `stats` [n,6,6]: actual hp, atk, def, spa, spd, spe. `power` [n,6,4]: power times accuracy, 0 for moves that do no damage. `physical` [n,6,4] bool. `kind` [n,6,4]: the attack's type as an index into `t.types`, -1 for none. `hit` [n,6,4]: power x its stat x 1.5 if of the user's own type.
- `effect` [n,6,4,E]: what each move does beside damage, in the order of `t.effects` (strings: burn, confuse, cure, drain, faint, first, flinch, force out, freeze, hazard, heal, last, lower, paralyse, poison, protect, raise, recoil, sleep, toxic and so on). Chances already count accuracy: 0.3 for a move that burns three times in ten. `raise` of a pure boosting move is the number of stages, `drain` and `recoil` are shares of the damage, `first` and `last` mean the move goes before or after others.
- `numbers` [n,9]: scaled team means of the six stats, best hit, mean hit, number of attacks.
- `chart` [types, types]: how well an attack of the first type does against the second (0, 0.5, 1, 2).

Shapes are known when the program is traced: use jnp operations, no Python branches on array values.

Rules: say nothing about which particular Pokemon, moves, items or abilities are good. Their names may not occur in a program. Structure is yours, facts about strength come from battles. Keep programs short and each about one thing.

Below: the programs now, their scores, what was tried before, and where the forecasts of new teams are off. Change ONE program: rewrite it, add one, or remove one. Prefer a change that should hold in runs you have not seen. The later points (after generations 40 and 80) are where the forecast is weakest and matters most.

Answer in exactly this form:

WHY: one or two sentences.
FILE: name.py (or REMOVE: name.py, and then no code)
```python
...
```
