The task is about a JavaScript program that plays six-against-six Pokémon singles in tournaments, in the games of the third generation at level {level}. It meets many other
programs, with its own team and with the teams of others, and only battles won count. Neither side sees the other team before the battle. Each time it has to choose, it gets
the position and returns the place of the action that it takes.

# What it is given

{state}

# What the fields hold

{values}

# Rules

Plain JavaScript without `require`, randomness, clocks or console, and without the words `eval`, `constructor`, `prototype`, `async` and `await`. It may define any functions
and constants, and keep what it likes in `notes`. It must not name any Pokémon, move, item or ability. `state.actions` is never empty. A choice may take at most ten million
steps.

Before its first battle a program chooses in some hundred recorded positions, of arbitrary and of good play. If it breaks in one, or returns a place that `actions` does not have,
it comes back with the error. In a battle that costs the battle. If it chooses in all of them just what a parent chooses, it comes back too, and is dropped if that stays so. A
change has to make a difference in positions that do occur.

# How to read a battle

In a turn that is shown whole you see who was in front, everything that the program could do with its number in `actions`, what it chose, and what happened then, in order. Both
sides choose at the same time, before anything happens. The facts have the names of the position, and those that are 0, false, "none" or empty are left out, as are an
`accuracy` or a `statChance` of 1 and `works` when it is true. For a switch, `deals` and `takes` are `give` and `take` of that Pokémon against the one in front, 0 when that one
has fainted. Pokémon have the number of their place in `mine` or `foes`. Health goes in percent where things happen, and is a share everywhere else. "(no hit)" is health lost to
anything but a move that hit. The turns between are on one line, with the health of each whole team, where 6.0 is six Pokémon at full health.

"rated" is the last number that the program itself gave an action before it chose. A program may compare moves and switches apart, or ask for a margin.

"better by 0.20 ± 0.05" is measured. The battle was played on from there many times, with the action that was taken and with this one, both programs choosing as they always do. What
the program could not know, above all the rest of the other team, was each time replaced by a guess that fits what it had seen, so nothing looks better because of a secret. At the
end the team had 0.20 more of six Pokémon's whole health left, less what the other had, than with the action taken, where 1 is all six. 0.05 is the error of that number.
These numbers come from new guesses that had no part in finding the place. A battle can be lost without any single clear mistake.

# The task

{task} The program may have at most {most} lines.
{parents}
# How to answer

{answer}
