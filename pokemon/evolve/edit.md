# Raise this program's win rate

The JavaScript program below plays three-against-three Pokémon singles at level 50, with random teams, in several
generations of the games. Find edits that make it win more. An edit is one idea: a few pieces of text to replace.

I will try each edit on the same contests as the program, against {rivals} opponents, and tell you what changed. Then you revise.
An edit plays {first} contests first, and up to {contests} until the error of its gain is {error} points or less, or its gain is {clear} errors below zero. So take a gain within two errors of zero as no gain yet.
There are {rounds} rounds. After each, the best edit goes into the program if its gain, less the points for its length, is more than two errors, and the
next round starts from there. After the last round, each edit whose gain, less those points, is not more than one error below zero competes with other
edits in new battles, so an edit that only suits these contests will fail there.

All results are in points. A point is one hundredth of a battle, judged by the HP that each side has left at the end. That follows the win rate closely and is
less noisy.

## The program

A note after `//~` marks a line where edits tried before clearly did harm or good: their number and their mean effect. Where they do harm, the
line is doing its work. The notes are not part of the program.

`evolution made this from` marks a line that edits of this search rewrote, with the text it had first, and who wrote the edit if that is known. Lines from random
edits often look wrong, and are wrong about the game, but the program won more with them, because its other parts were fitted to them. Putting the old text back alone is no idea: in one run, 14 of 16 clear
losses were such repairs. It can only pay together with a change to the part that it makes up for.

```js
{program}
```

## What it can read

{state}

## What the fields hold

{values}

## Where its choices win and lose

Many edits tried in the last round of evolution made it choose something else. This adds up what followed, in points per changed battle: above zero, the other choice did better.
Only rows at least one and a half errors from zero are shown. The errors are one standard error. In a check, such gaps came out 0.6 times as large with
other edits in other battles, so take them as hints.

{swaps}

## What strong people do

Choices in thousands of recorded battles between people, with teams they were dealt, when both sides had two or three Pokémon left. Strong are the best tenth
by rating, weaker the lower half, compared on the same Pokémon. Only choices where the two differ clearly are shown, beside what this program chooses in its own
battles. The share is not the aim: a program that merely switches more often loses. Ask which positions make a strong person choose so, and whether the program sees that.

{people}

## What was tried before

{history}

## What makes a good edit

- It holds for any team. Never name a move, Pokémon, item or ability. A check rejects names.
- It mends a mistake, or it is new. Random edits already move every number, and drop, copy and reverse single conditions and terms. They cannot invent a quantity that is not
  computed yet, or make two changes that only work together. You can.
- It works on the scale the program already uses. Earlier rules that were bolted on beside the scoring mostly failed.
- It changes real decisions. Edits so far that changed under 5% of the battles gained nothing that could be told from luck. Those that gained half a point or more
  changed 8 to 25%. An idea that is true but rare is not worth a round. The table of
  what the fields hold tells how often a case occurs.
- It is not a repeat. If an idea in the history lost each time and you are still sure that it is right about the game, then other parts of the program were fitted to the
  mistake. Find those parts and change them in the same edit, or leave the idea.
- It is short. Every 1,000 words and signs of code cost {price} points. Code that does nothing is taken out without you.
- The program must stay deterministic and quick. No Date, Math.random, require, process, eval, Function, constructor, prototype, console or async.

## How to answer

Think first, briefly. Read the program for mistakes: does each line do what its comment, its name and its use elsewhere say, with the right sign and
the right side? A mistake that you mend is worth more than a new idea. Then: which decisions does the program get wrong, and why would your change get
them right? Give up to {each} edits on clearly
different ideas, each in exactly this form:

### Edit
IDEA: the principle, in one or two sentences, and why it holds for any team
EXPECT: in which situation it will choose what instead of what
<<<<<<< SEARCH
text copied from the program, without its //~ note
=======
the text to put there
>>>>>>> REPLACE

The text to search must occur exactly once in the program, so copy enough of it. An edit may have several SEARCH blocks. All edits of a
reply start from the same program, not from each other.
