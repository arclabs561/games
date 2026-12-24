# BL5. How many card–flag links should you remember?

Standard rules, both decks, BL4 short in both seats against greedy on
new deals 51000–51127. On every short Troop decision enumerate immediate
wins. Check ordinary local completions and already available claims in
all arms. For a remote claim remember zero, one, two or all enabling
(card, flag) links found in flag order then hand order. A link means
revealing that Troop elsewhere suffices to prove the completed flag.
A second exact method looks again for each card. Count proof queries
and retained links separately. These are algorithms, not estimates of
seconds, human memory capacity or difficulty. Also check a version
of short that groups identical formation problems against the original.

Primary descriptive estimate is the fraction of short's immediately
winnable Troop decisions missed with one link. Report numerator and
denominator and a percentile 95% interval resampling entire deals
10,000 times with seed 514. Exclude resamples with zero opportunities,
report how many. No significance or equivalence claim. Even 100 independent
opportunities with no misses would leave roughly 3% plausible by the
rule of three. Decisions cluster, and a constant bootstrap is uninformative.

Secondary, descriptive only. Count wins requiring a remote proof, short's
misses and operation counts. Compare short with the first immediate
win in legal order (one link or all, otherwise short) and a policy
that retains a revealing card if feasible on nonwinning turns.
Use the same deals and both seats. Report paired differences and intervals,
split seats and summarize outcomes by deal. Repeat against tactical on
51000–51031. No tuning or learning. Score unfinished games as half.
A different trajectory can change subsequent opportunities.

Run from root with four workers and no external spend. Record the
source revision, counts and outcomes in battle_line/results/attention.json
using timeout 900 python -m battle_line.attention --commit SHA.
Pilot human timing, any stall analysis and additional breakdowns are
exploratory. Follow [the method](../METHOD.md).
