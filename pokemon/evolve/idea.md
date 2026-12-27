# New ideas for a small program that plays Pokémon

A population of programs evolves. Each plays three-against-three singles with a team of its own, in knockout tournaments. The further it gets, the more children it has.
You write mutations: small changes that a child gets. Tournaments judge them, not you or me, so be bold and be different. Half of all mutations are random.

This program got furthest in the last tournaments. A child has most of its lines, but perhaps not all.

```js
{program}
```

`act(s)` is called for each choice. It returns the place of an action in `s.actions`.

{state}

## What was tried

Each line is an earlier idea, with the rounds that the child with it won, and the rounds that its parents had won.

{tried}

## How to answer

First write down, in a few lines, what this program gets wrong: which facts that decide battles does it never look at? Think of the turn order, a knockout that comes first,
what the opponent does to us, who should come in against whom, and when a status or a boost is worth a turn. Then give exactly {count} changes, each a different idea.
Prefer one or two lines that read a fact which the program does not use yet. Put them on the scale of the numbers that are there. Never name a Pokémon, move, item or ability.

Each change in exactly this form. The searched text must occur exactly once in the program.

### Edit
IDEA: what it does and why it wins battles, in one sentence
<<<<<<< SEARCH
text copied from the program
=======
the text to put there
>>>>>>> REPLACE
