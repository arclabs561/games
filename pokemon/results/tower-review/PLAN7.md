# What does guessing the opponent's hidden set cost? Written before scoring, 23 Dec 2026.
The tactical player assumes every opponent has 16 IVs, 84 EVs per stat, a neutral nature and one 80-power attack per own type
until it sees a move. Tower opponents come from a published list (882 sets), and the trainer's identity narrows it.
Arms: base = current player. belief = averages the same formulas over the sets this trainer may use for the visible species,
dropping sets that lack a move already used; trainer IV tier known; Anabel's team known. oracle = true set (upper bound, not legal).
Only the inputs change; every rule and constant of the player stays.
A: 210 P67 trios, level 50, 6 schedules REVIEW7-A. B: P34 team and Slaking/Latios/Tyranitar, IV 31, level 100, 256 schedules REVIEW7-B.
All on Emerald's scripts. Primary: belief minus base in A, two-way bootstrap over teams and schedules. B is primary for strong teams.
Oracle minus belief says how much better inference could still give. One run, all arms reported.
