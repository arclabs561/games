The task is about a JavaScript program that plays Pokémon singles in tournaments, with {games}. It meets many other
programs, with its own team and with the teams of others, and only battles won count. A battle that is not over after {turns} turns counts as half a win for both, and between equals the health that is left decides. Neither side sees the other team before the battle. Each time it has to choose, it gets
the position and returns the place of the action that it takes.

# What it is given

{state}

# How the game works

{mechanics}

# What the fields hold

{values}

# The moves that are met

Every move of the Pokémon that are played with, without its name, and how many of a hundred have it. What is 0, false, "none" or empty is left out, as is an `accuracy` of 1. `uses` is what it has at first.

{moves}

# Rules

Plain JavaScript. The only chance in it is `state.luck`. None of these words may stand in its code, neither as a name nor in a text: {banned}. It may define any functions and constants, and keep what it
likes in `notes`. It must not name any Pokémon, move, item or ability. `state.actions` is never empty. A choice may take at most {steps} steps.

Before its first battle a program chooses in all the positions that the values above come from. If it breaks in one, or returns a place that `actions` does not have,
it comes back with the error. In a battle that costs the battle. If it chooses in all of them just what a parent chooses, it is dropped without a battle. A
change has to make a difference in positions that do occur.

# How to read a battle

In a turn that is shown whole you see who was in front, everything that the program could do with its number in `actions`, what it chose, and what happened then, in order. Both
sides choose at the same time, before anything happens. The facts have the names of the position, and those that are 0, false, "none" or empty are left out, as are an
`accuracy` or a `statChance` of 1 and `works` when it is true. For a switch, `deals` and `takes` are `give` and `take` of that Pokémon against the one in front, 0 when that one
has fainted. Pokémon have the number of their place in `mine` or `foes`. Health goes in percent where things happen, and is a share everywhere else. "(no hit)" is health lost to
anything but a move that hit. The turns between are on one line, with the health of each whole team, where 1 is one Pokémon at full health.

"rated" is the last number that the program itself gave an action before it chose. A program may compare moves and switches apart, or ask for a margin.

"better by 0.20 ± 0.05" is measured. The battle was played on from there many times, with the action that was taken and with this one, both programs choosing as they always do. What
the program could not know, above all the rest of the other team, was each time replaced by a guess that fits what it had seen, so nothing looks better because of a secret. At the
end the team had 0.20 more of its whole health left, less what the other had, than with the action taken, where 1 is a whole team. So it is a coarser measure than that of most ratings, which are in shares of one Pokémon. 0.05 is the error of that number.
These numbers come from new guesses that had no part in finding the place. A battle can be lost without any single clear mistake.

"Positions like turn 18" tells what that kind of action was worth wherever it could be taken in the battles of this run, the good and the bad cases together. If that is below zero, the
mistake that is shown is an exception, and a rule made of it alone would lose battles.

# The task

{task} The program may have at most {most} lines.

Where comments in a program or earlier changes speak of A, B or a parent, they mean older programs that are not shown. Write comments that make sense to somebody who sees your program alone.
{parents}
# How to answer

{answer}
