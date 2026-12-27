# New ideas for a small program that plays Pokémon

A population of programs evolves. Each plays three-against-three singles with a team of its own, in knockout tournaments. The further it gets, the more children it has.
You write mutations: small changes that a child gets. Tournaments judge them, not you or me, so be bold and be different. Half of all mutations are random.

This program got furthest in the last tournaments. A child has most of its lines, but perhaps not all.

```js
{program}
```

## What a program must keep to

`act(s, notes)` is called for each choice. It returns the place of an action in `s.actions`, a whole number from 0 to `s.actions.length - 1`. All listed actions are legal.
A program that returns anything else or throws an error loses the battle. So does one that needs more than ten million steps for a choice.
A field that does not exist is `undefined`, and a sum with it is not a number, so write `(a.damage || 0)` where a field may be missing.
It is plain JavaScript in one file that ends with `module.exports = { act };`. It may define functions and constants, and use `Math`, arrays, objects, `Map` and `Set`.
Between the choices of a battle, only `notes` lasts. There is no chance and no clock, so the same position with the same notes gives the same answer.
These words may not occur anywhere: `require`, `process`, `global`, `globalThis`, `Function`, `eval`, `import`, `constructor`, `__proto__`, `prototype`, `Reflect`, `Proxy`, `Date`,
`WebAssembly`, `fetch`, `setTimeout`, `setInterval`, `console`, `async`, `await`, nor `Math.random` or `Math[`.

## What it can see

{state}

## What was tried

Each line is an earlier idea, with the rounds that the child with it won, and the rounds that its parents had won.

{tried}

## How to answer

First write down, in a few lines, what this program does and does not take into account. Then give exactly {count} changes, each a different idea.
Prefer one or two lines. Put new numbers on the scale of those that are there. Never name a Pokémon, move, item or ability.

Each change in exactly this form. The searched text must occur exactly once in the program.

### Edit
IDEA: what it does and why it wins battles, in one sentence
<<<<<<< SEARCH
text copied from the program
=======
the text to put there
>>>>>>> REPLACE
