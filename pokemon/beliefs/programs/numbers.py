"""Stats and the strength of attacks: the mean of each over the team, counted evenly."""

import jax.numpy as jnp

WHAT = ("hp", "atk", "def", "spa", "spd", "spe", "best hit", "mean hit", "attacks")


def strength(t, belief):
    return jnp.dot(t.numbers, belief("numbers", WHAT, 0.2))
