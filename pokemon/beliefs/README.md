# Belief programs for team evolution

An evolution loop makes many teams and can only try a few, so it needs a guess of which new teams will
be strong. Here that guess is a handful of small [NumPyro](https://num.pyro.ai) programs in `programs/`. Each gives every team a
number, the numbers add up to a strength in log-odds, and battles teach the unknown numbers in them.
What one run taught can be the starting point of the next (a memory), and a language model can rewrite
the programs, one a round.

```sh
alias beliefpy='PYTHONPATH=. uv run --no-project --python 3.12 --with numpyro --with jax python'
node EVOLVE/universe.js SIM gen3ou > facts.json      # then add `chart`, the type chart
python3 -m pokemon.beliefs.data facts.json DATA RUN...
beliefpy -m pokemon.beliefs.rewrite DATA OUT 10 sonnet NAME...
beliefpy -m pokemon.beliefs.score memory DATA OUT/programs memory.json NAME...
beliefpy -m pokemon.beliefs.score DATA scores.json EVOLVE today=today new=OUT/programs+memory.json -- OTHER_NAME...
```

- The model never touches how it is judged. Battles are compared with the strengths in `model.py`, and
  forecasts are scored on results of teams that had not played when the forecast was made.
- A written program may only do arithmetic with `jax.numpy`. It may not name a Pokémon, move, item or
  ability: which of them are good has to come from battles.
- The runs that the model sees are not the ones that decide. Rewriting many times on the same battles
  finds changes that only fit those.
- The battles are the memory that counts. A saved memory is a summary for one set of programs, and is
  made anew when they change.

`just belief-test` runs the tests. Whether rewriting beats the three programs written by hand is being
measured.
