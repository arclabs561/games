# BL2. Can a hand plan beat tactical?

Freeze the BL1 tactical opponent. Test the TypeScript planner on 64 new
standard deals 18100–18163 with both seats, all Tactics and the usual
200-turn limit. Keep the card shuffle, rules and opponent fixed. Development
deals below 1000 and BL1 replays are exploratory. There is no training.

The sole primary metric is mean score minus 0.5 against tactical, averaged
over seats within deal. Count wins as 1, losses as 0, stalls and cutoffs
as 0.5. Use the BL1 two-sided sign-flip test and percentile bootstrap with
10,000 repetitions, seeds 812 and 813. Report the interval and outcomes
even for a loss. The paired SD is at most 0.5, so 80% power at 5% significance
requires about 17.5 points in the conservative case. This is a test for
large differences and is underpowered for a five-point improvement.

Secondary checks play the same planner in advanced mode against tactical
on deals 18200–18215 and against BL1 search with eight simulations in
standard mode on deals 18300–18315. Both checks swap seats. They describe
other matchups without ranking algorithms. These are software opponents.

From the repository root run
`timeout 900 python -m battle_line.tournament --commit "$(git rev-parse HEAD)"`.
Record the commit, paired outcomes and summaries in
`battle_line/results/planner.json`. Use four local workers. Expect a few
minutes, hard cap 15 minutes. No paid infrastructure. Follow
[the method](../METHOD.md).
