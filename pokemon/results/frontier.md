# What should a Tower player train?

The first Tower study (P5) tested two level brackets. P6 broadened the species
pool at level 50. These are Generation III Showdown simulations. Both studies
heal the team for each fight and keep the same three members in order. They
lack the cartridge's advancing trainer schedule, Frontier Brain, NPC logic
and persistence across a real save. A perfect set is a block of seven wins.
A streak can straddle blocks.

## Wider search saturated the selection panel

Across five paired seeds the width-1,024 and random finalists matched
exactly, including order and player. Each appeared within the first 512
draws, before width 1,024 had produced any offspring. All methods kept
the first perfect score, so even quadrupling the budget from 512 to
2,048 changed no finalist. The 14 selection opponents were too few
to reward further improvement.

| Width | Mean wins out of 56 | Seed range | Perfect sets out of 40 |
|---|---:|---:|---:|
| 16 | 42.2 | 30–51 | 8 |
| 64 | 47.0 | 42–50 | 11 |
| 256 | 51.2 | 48–53 | 20 |
| 1,024 | 51.4 | 48–54 | 21 |
| Random | 51.4 | 48–54 | 21 |

The [planned comparison](../../experiments/plans/P6.md) of width 1,024
minus 16 gave +16.4 percentage points (paired 95% interval +2.5 to +32.5).
Resample seeds and common seven-game blocks together, 10,000 draws, seed 0.
Opponents had at least 420 base stat points per member. All five searches
use the same specimen box and fresh panel. These are proxy results.
For instance seed 2 drew Latios, Seaking and Metagross with the damage
player. They went 54/56 with a longest streak of 36. That example cannot
establish a best team. A useful follow-up would race tied candidates against
more selection opponents before using a new test panel.

[Checkpoints](width-summary.json) and [recount](width-check.json) cover
613,032 simulated games including 166 ties and no turn caps. Caching
identical inputs reduced actual work. Six workers completed the job in
357 seconds including setup and trace writing, about 1,720 games per second.
The job began at e70fd899f5a47514cb0a8a12055be25f43d8fc92. The recorded
revision b755d216ad9d24b9ba15844f162f7f078098ef4e was read at completion.
Only reporting and portrait files changed in between. [Rendering](dome-performance.json)
two plots and a Dome team sheet took 0.334 seconds median over five warm
runs, range 0.332–0.352 seconds. Output bytes matched across runs.

## Which species can enter?

[Bulbapedia](https://bulbapedia.bulbagarden.net/wiki/Pok%C3%A9mon_availability)
lists 220 Emerald species across mutually exclusive choices.
[Emerald Only](https://altissimo1.github.io/Main-Series/RSE/Pokedex/emerald-only.html)
counts 212 on one save. This subtracts two starter lines, the other roamer
and one of two Moon Stone evolutions. The [Frontier ban list](https://github.com/pret/pokeemerald/blob/6794a61d4d2d1efdc5a8002bd0fd05ac2a06f516/src/frontier_util.c#L679)
removes Kyogre, Groudon and Rayquaza. The 209 remaining names match
the independently constructed encounter and evolution catalog at level 50.
The scenario chooses Mudkip, Latios and Delcatty. It allows the Battle Frontier
NPC trade of Skitty for Meowth and breeding with Ditto. No external trade,
distribution event or cloning is assumed. The species test checks the alternate
Wigglytuff scenario too.

P6 uses one specimen per species, with six independent uniform IVs, a uniform
nature, the first ability, no held item and 508 EVs split among HP, Attack,
Special Attack and Speed. The fixed spread is a control, not a training
recommendation. The [record](width.json) includes each specimen's routes,
moves, sources, level and stats. Some sets have fewer than four moves.
Move Reminder uses, EV removal, breeding, finding rare species and the time to
train or reset are unpriced. Smeargle needs several Sketch uses including
Spore from a level 54 Shroomish partner. The legality check is per set.
Species membership alone cannot certify all the exact stat rolls on one save.

## Did the player or the team help?

With a smaller fixed box, [P5](tower.json) crossed the selected roster and
player with the initial roster and power rule. Means are wins per 56 fresh
battles across five search seeds. The same opponents and seeds appear in all
four cells. The selected player can itself be the power rule.

| Level | Initial | Change player | Change trio | Change both |
|---|---:|---:|---:|---:|
| 50 | 35.8 | 34.2 | 37.0 | 38.4 |
| 60 | 36.6 | 37.8 | 40.2 | 40.8 |

The combined differences have paired 95% intervals of −11.4 to +22.9 and
0 to +15.7 percentage points respectively. Both initial and joint selections
cleared two of 40 full blocks at each level. The tactical opponent used
switches and damage estimates. The engine logged 560 sun and 176 rain
activations in 8,218 distinct games. Neither residual weather was activated
in P5. Tests separately check sand, hail, weather Speed abilities, entry
hazards, screens, type immunities and paralysis. The first attempt stopped
when Magnet Pull trapped Magneton. The [amendment](../../experiments/plans/P5.md)
preserves the first 1,750 games and corrects voluntary switching.

## How reliable are the decisions?

In [P3](dome.md), 379 of 5,568 opening choices had an alternative with a
strictly better noncritical damage range, no lower priority and at least the
same accuracy. These are choices, including moves that never executed.
This [audit](dome-audit.json) knows both sets and ignores side effects.
Gyarados against Gardevoir chose Surf (28–34 HP) over Strength (73–87 HP).
All 21,556 move requests matched the scripted rule. The rule ignores stats.
The newer damage player estimates from actual own stats and a neutral
opponent prior. The tactical rule adds survival and selected field effects.
It estimates one reply, can miss immunities and cannot claim optimal play.
The [Emerald paralysis calculation](https://github.com/pret/pokeemerald/blob/6794a61d4d2d1efdc5a8002bd0fd05ac2a06f516/src/battle_main.c#L4650)
divides integer Speed by four. At 43 the pinned simulator returns 11, whereas
Emerald yields 10. A close turn order could differ.

The [P4 grouped check](dome-scout.json) predicted held-out trio scores in the
old box. Mean absolute errors were 2.12 wins for Ridge, 2.75 for Extra Trees
and 3.17 for a constant mean, out of 24. Five folds kept all orders of each
trio together. Forest errors ranged from 2.74 to 2.77 across seeds.
These models screen candidates. No predicted wins count as battle results.
Recombining independent P3 entries gives 40/48 for T16 A with T30 B,
the unique best of 842 disjoint recorded combinations. No new battles
were played for that calculation. It cannot transfer to Tower, where all
three slots interact.

## What to reuse

- [Jansen, De Jong and Wegener](https://doi.org/10.1162/106365605774666921)
  motivate comparing offspring widths at equal evaluation budgets.
- [Reis and colleagues](https://doi.org/10.1109/tg.2023.3273157) compare
  individual strength and teammate synergy in automated Pokémon team building.
  A matched substitution would isolate synergy better than pick frequency.
- [Gaier, Asteroth and Mouret](https://arxiv.org/abs/1806.05865) use surrogate
  models to explore diverse solutions. Forest disagreement here is only a
  heuristic. P6 uses measured fitness and no surrogate filtering.
- [Foul Play](https://pmariglia.github.io/posts/foul-play/) uses search over
  possible opponent states. A bounded lookahead player would provide a useful
  comparison before training a new agent.
- [Metamon](https://arxiv.org/abs/2504.04395) uses offline reinforcement
  learning on human replays. [AlphaStar](https://deepmind.google/blog/alphastar-grandmaster-level-in-starcraft-ii-using-multi-agent-reinforcement-learning/)
  motivates retaining historical opponents to check forgetting. No external
  checkpoint, human replay or learned battle player enters these results.

## Rebuild the plots

From the games root, use the Pokémon dependency group. The public artwork
is fetched to a directory outside Git and checked against a pinned manifest.
The scripts use the recorded results. They do not launch optimization.

```sh
export MPLBACKEND=Agg
uv run --group pokemon python -m pokemon.emerald_portraits /tmp/emerald-art
uv run --group pokemon python -m pokemon.dome_figures --portraits /tmp/emerald-art --out /tmp/charts --all
uv run --group pokemon python -m pokemon.tower_report --portraits /tmp/emerald-art --out /tmp/charts
uv run --group pokemon python -m pokemon.width_report --portraits /tmp/emerald-art --out /tmp/charts
uv run --group pokemon python -m pokemon.frontier_gallery /tmp/charts
```

Use --trace with either Tower report to verify local raw records. Run
pokemon.dome_perf with --input pokemon/results/dome.json, --portraits and
--out to measure a warm two-plot, one-roster render. Run pokemon.tower_live
with --run, --out, --portraits, --root and --sim during P6 for a selection
snapshot. The local HTML refreshes every five seconds. The raw records
and downloaded portraits stay outside the repository.

## One Pokémon fights

[Smogon’s 1v1 overview](https://www.smogon.com/articles/1v1-oldgens)
describes registering up to three and sending one. [P8](duel.json) used
custom Emerald sets and compared two separate questions. Without preview,
enumerating all 209 species with three scripted players picked Latios with
the power rule at 27/28. It won 56/56 fresh games against 43 distinct species.
The first opponent from each triple was used, so the test repeats some species.
This does not show Latios beats every opponent. Its Calm specimen had 17 Special
Attack IVs and 15 Speed IVs.

With preview, each player saw the other three species and picked one secretly.
At 128 evaluations, width 16 averaged 51.2 fresh wins, width 64 averaged 49.6
and random search 42.2, all out of 56. The paired interval for 64 minus 16
was −9.6 to +2.5 percentage points. The width-16 seed-1 trio picked Latios
all 56 times. [Pick counts](duel-check.json) help distinguish that case
from a useful rotation. Neither format is a cartridge Tower tournament.

[Six-on-six](singles.json) used fixed order, no preview and the same
209-species box. Widths 16 and 64 averaged 48.6 and 44.8 of 56, against
48.0 for random sampling. The paired interval was −21.1 to +13.6 percentage
points. The separate P7 and P8 panels have different opponents. Neither
estimates the causal effect of changing battle format.

Before the gallery command above, run the two additional renderers together.

```sh
uv run --group pokemon python -m pokemon.singles_report --singles pokemon/results/singles.json --duel pokemon/results/duel.json --art /tmp/emerald-art --out /tmp/charts
```

## Overnight Tower run

Read the [first-seed audit](p9-audit.md) with these results. P9 carried
earlier standings through ties and its opponent could choose Earthquake
against Levitate. P10 tests [inherited preferences and whole-build
transfer](mating.md) against a simpler control. It uses fresh schedules
and a corrected player. Do not pool the two versions.

The [P9 plan](../../experiments/plans/P9.md) keeps imperfect specimens fixed
while varying EV goals, held items, coverage, order, teammate combinations
and player policy. The starter population uses P6 trios. The comparator
retains incumbents and draws random challengers. It is stronger than
starting over from scratch. Ridge screens 200 mutations from generation two.
All actual scores come from Showdown. Race finalists face 233 games over
four rounds. The 4,900 fresh opponents are held out until every seed finishes.
Any live race score is provisional. The independent IV condition varies
IVs while holding nature and ability fixed. This is sensitivity to imperfect
specimens, not a prediction of breeding time.
