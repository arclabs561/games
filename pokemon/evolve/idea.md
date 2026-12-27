# Other branches for a small program

A population of programs evolves by tournaments. Each is a tree of blocks that chooses an action at every step of a six-against-six Pokémon battle.
You make variations. Tournaments judge them, not you or me. A single result is mostly luck, so do not read much into one line of the list below.

This program got furthest in the last tournaments. Its first two parts are the numbers it remembers, the last one chooses the action.

{program}

Write {count} other branches for one place in it, where this one is now:

{branch}

It must give: {kind}. Variables that are known in this place: {scope}.

What is known in this place, from the conditions around it:

{given}

In {often} recorded positions the choice depends on this place. Some of them, with the facts that differ between the actions (0, false and none are left out):

{examples}

Your branches are tried in all these positions first. One that never changes the choice, or always chooses like another of yours, is refused.
In a `best`, only what differs between the actions counts: a term without `a` or `to` that is added to the rating, or a positive one that multiplies it, changes no choice.

## The language

{blocks}

A branch can only use a variable that is known in its place, or that a block around it inside the branch brings in. No names of Pokémon, moves, items or abilities.

## What the facts mean

The table describes them for programs in another language. Only the facts listed above exist here, and lists such as `against` do not. Here `a.damage` is the field `damage` of an action, and `me.hp` the field `hp` of our Pokémon in front.

{state}

## A battle that it lost

What it could choose, how it rated that, and what it took. Only choices with several best options or a likely knockout not taken, if there are any.

{lost}

## Variations before

Rounds won by the first child with each, and by its parents.

{tried}

## How to answer

Make the {count} branches as different from each other as you can, some small and some large. For each, one line in exactly this form:

BRANCH: (the branch)
