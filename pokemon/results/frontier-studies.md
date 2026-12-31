# Frontier study records

[Review 03](review-03.md) covers the normalized radar charts, the five-seed player audit, competitive diagnostics and the next controlled comparisons.

The plans, code and compact results belong to the games repository.
Start with this index when resuming the research. Studies from P110 on, in which
players and teams evolve, are in the [changelog](../CHANGELOG.md) instead. The [method](../../experiments/METHOD.md)
sets the preregistration and reporting rules. The [field guide](frontier-cheat-sheet.md)
answers the project questions.

The [question tree](frontier-foundations.md) connects game rules,
acquisition, player information and optimization. [P55–57](p55.md)
compare rematches, player corrections and difficult opponents.
[P58](p58.md) tests a single neural policy across four generations.
Use its audited panel for the player benchmark. P53–57 retain
historical rosters affected by the validator issue described in P55.

## How much do teams differ?

Open mating.html#methods to compare [local refinement](p111.md),
[training allocations](p112.md), [a Gaussian process](p113.md),
[categorical edits](p114.md), [program evolution](p115.md) and
[strategy archives](p116.md). Each comparison has its own control.
Two studies measure individual battles. The others use Tower streaks.
The archive study also gives an empty strategy category zero credit.
[P117](p117.md) checks whether gradients add anything beyond taking
the four highest predictions. It reuses the [P114 options](p114-options.json)
and draws new trainer lists. The gallery reports the effect of leaving
one paired group out at a time. That range describes sensitivity to
which groups were sampled, separately from the bootstrap interval.

[P118](p118.md) compares two ways to pick the next IV edit. One starts
with evidence from 20 earlier matchups. The other learns from the current
matchup alone. Both try eight IV vectors. The 32 starts per matchup reuse
the same battles, so we count 76 test matchups.

[P102](p102.md) varies one IV or training allocation while holding the
matchup fixed. [P106](p106.md) varies all six IVs together and measures
which effects repeat across independent battle luck. See mating.html#p102
for the individual sweeps and mating.html#p106 for the interaction table.

[P103](p103.md) checks whether the chosen parents supplied distinct
traits. [P104](p104.md) lets teams inherit a mate preference. See
mating.html#genome for the family inspector. Rebuild its records with
`python -m pokemon.p104_family P104_FOLDER`. The original reports
resampled attempts inside runs. The inspector also resamples whole
run pairs once because the variation among those means already includes
variation in the attempts.

[P105](p105.md) enumerates compatible whole Pokémon from recorded parents.
[P107](p107.md) compares the next selection and includes a
[tie sensitivity replay](p107-unique.md). [P108](p108.md) follows three
generations. The [research notes](evolution-research.md) explain why
coverage, inheritance and performance need different tests.

[P101](p101.md) runs full Tower streaks with the look-ahead player.
Open mating.html#p101 to compare a fresh draw, standard evolution and
revised evolution from the same starts. The [plan](../../experiments/plans/P101.md)
defines which changes are shared and how the budget is divided.

[P100](p100.md) compares three players on the same P98 finalists. Open
mating.html#players for the paired battles. Open mating.html#trace to
follow the variety of the teams, duplicate entries and the cost of edits
over the four original rounds.

[P98](p98.md) keeps every starting team in the final test alongside the
chosen teams. Open mating.html#starters for the score distribution and
mating.html#gene-counts for the range of moves, training and innate traits
tried for each species. The player stays fixed throughout.

[P87](p87.md) compares sending the fastest Pokémon first with using
earlier results by species. It counts shorter streaks, longer streaks
and identical scores from every starting order.

[P90](p90.md) and [P93](p93.md) compare ways to choose a shortlist
from individual Pokémon scores and team streaks. [P91](p91.md) samples
losses even at stages a player would rarely reach. [P92](p92.md)
tests planning against possible and revealed opponents on full attempts.

[P86](p86.md) counts how many species and pairs recur among the finalists,
finds teams with no shared species and measures how much a single rating
misses in a separate head-to-head tournament.

[Which Pokémon should go first?](p83.md) measures how often a swap
changes a streak, how much a player can predict from species alone
and how to spend three practice attempts. [Worker measurements](p82.md)
record the separate runtime comparison.

[P81](p81.md) treats the lead and both reserve positions as part of
the team. It extends P80 from one order per species set to all six.
The first example compares Metagross, Latios and Ursaring over 256
shared attempts per order.

[P80](p80.md) tests one setup for every unordered trio in the 209-species
catalog. The gallery separates coverage from completed battles and ranks
finalists only after their independent rematches.

[P79](p79.md) changes how we pick parents while keeping mating and mutation fixed.
Open selection.html to replay any of 1,680 contests and change the order of opponent lists.

[P78](p78.md) retested every P76 finalist on 200 new opponent lists.
Mating still led by 2.72 wins. The old leader placed seventh.
Open mating.html#repeat for the paired comparisons and mating.html#spread
for the species inheritance calculation.

[P77](p77.md) compares inherited, redrawn and fixed mutation settings.
The three latest samples together cover 33,624 unordered species trios
out of 1,499,784. Open mating.html#space for the counting rule.

[P75](p75.md) screened 20,000 distinct species trios and checked 13
setups for each finalist. Open finalists.html to inspect the scores.
[P76](p76.md) compares two-parent mating with mutating one parent
across the full solo catalog. Open mating.html to trace the finalists.
The [evolution research notes](evolution-research.md) distinguish
inherited mutation settings from sensitivity to individual edits.

[P74](p74.md) opens the species and player choices. Changing species
and order improved 26 of 32 runs over editing builds alone. Swapping
the players left most of the difference between selected teams intact.
Open layers.html to inspect each candidate and its rules.

[P72](p72.md) compares 61 builds per method. [P73](p73.md) uses the
same opponents to compare four slots across 20 populations with
16 slots across four populations. Both averaged about 12.4 wins
before losing. Early gains shrank on new opponents.

[P70](p70.md) tested corrections to the battle player with the teams
held fixed. [P71](p71.md) used that player to compare 13 builds per
method per lineup. Evolution averaged 0.116 more wins than independent
edits, with an interval spanning zero.

[P69](p69.md) holds the P67 species and positions fixed while sampling
moves, training, specimens and items. It compares 1,890 crossover
children with 1,890 fresh draws from the same starting populations.
Open builds.html to inspect the two parents and the mutation.

[P66](p66.md) tests 240 trios with three players. [P67](p67.md)
tests 210 level-50 Tower trios on fresh schedules. [P68](p68.md)
checks whether predictors recover the spread on unseen teams.
Open the generated landscape.html to inspect all three thirds.

## Can better decisions survive a new setting?

[P59](p59.md) tried full-information opening search. Its budget only
covered one decision layer. [P63](p63.md) completed a second layer
and changed 117 opening choices without increasing total wins.
[P60](p60.md) tried adding a learned action value to a frozen
network. The estimate improved on average but remained uncertain.

[P61](p61.md) evolved player rules from battle summaries. [P65](p65.md)
equalized how many inherited settings actually changed. [P62](p62.md)
tested four fixed trios in the level-50 Tower. [P64](p64.md) gave each
of them five different players on the same schedules. The [gallery
template](../evolution.html) shows both parents, every child and
the evidence behind each model proposal.

## From one turn to a tournament

The [reproduction guide](../README.md#run-the-simulations-and-check-the-evidence)
links the gallery to its inputs. Read [P41](p41.md) for memory and lead
choice, [P42](p42.md) for support rules, [P44](p44.md) for opening choices
and [P45](p45.md) for later decisions. [P43](p43.md) prompted a corrected
[equal-budget comparison](p46.md) and a [sensitivity check](uncertainty.md).
[P47](p47.md) separates survival from opponent difficulty.
[P48](p48.md) tests direct matchups and [team mixtures](team-equilibrium.json).

[P49](p49.md) holds the champions fixed while new opponents evolve.
[P50](p50.md) compares time averages with independent paths.
[P51](p51.md) changes one team member at a time and [P52](p52.md)
checks whether changing reserve order can break the loop.
[P53 and P54](p53.md) test replacement rules and practice schedules
against new opponents.

## Earlier studies

| Study | Question | Recorded evidence |
|---|---|---|
| [1](../../experiments/plans/P1.md) | Does type equilibrium predict usage? | [Results](p1.md), [data](p1.json) |
| [2](../../experiments/plans/P2.md) | Does switching change the equilibrium? | [Results](p2.md), [burn investigation](p2-forensics.md), [data](p2.json) |
| [3](../../experiments/plans/P3.md) | Does teammate replacement help? | [Dome report](dome.md), [data](dome.json) |
| [4](../../experiments/plans/P4.md) | Can a surrogate screen trios? | [Grouped model check](dome-scout.json) |
| [5](../../experiments/plans/P5.md) | Can teams and players improve together? | [Tower data](tower.json), [report](frontier.md) |
| [6](../../experiments/plans/P6.md) | How much search width helps? | [Width results](width-summary.json), [recount](width-check.json) |
| [7](../../experiments/plans/P7.md) | What changes in six-on-six? | [Singles data](singles.json), [report](frontier.md) |
| [8](../../experiments/plans/P8.md) | What if only one Pokémon fights? | [Duel data](duel.json), [recount](duel-check.json) |
| [9](../../experiments/plans/P9.md) | What does an overnight race find? | [Audit](p9-audit.md), local tower-night |
| [10](../../experiments/plans/P10.md) | Does inherited mate choice help? | [Methods](mating.md), local tower-ecology |
| [11](../../experiments/plans/P11.md) | Can evolution beat prior finalists? | [Selection audit](p11-selection-audit.md), local scale-run |
| [12](../../experiments/plans/P12.md) | Does guided admission beat ordinary evolution and random search? | Planned, [sampler](../p12_sampling.py) and [runner](../p12_run.py) |
| [13](../../experiments/plans/P13.md) | Does breadth compensate for fewer generations? | Planned, [width driver](../p13_width.py) |
| [14](../../experiments/plans/P14.md) | Did the move pool handicap Salamence and Metagross? | [Mechanics audit](p14.md), [paired results](p14.json) |
| [15](../../experiments/plans/P15.md) | When should Horsea choose Surf? | [Proof](p15.md) |
| [15-rematch](../../experiments/plans/P15-rematch.md) | Do those moves still help against Emerald's own trainer AI? | [Rematch](p15-rematch.md), [seed counts](p15-rematch.json) |

The [portable receipts](frontier-receipts.json) record the producing code,
simulator revision, seed counts and hashes for Studies 9–11. Completed
Studies 9 and 10 include final rates and intervals. Study 11's receipt
captures stable inputs while its raw folder records current progress.
Selection scores are provisional. Keep the cutoff and sampling caveats
beside any claim based on Study 11.

## Local artifact map

The run root for this session is the Codex workspace named
pok-mon-battle-frontier-team-optimization, under its 2026-12-20 date folder.
Use RUNS for that directory in commands.

- tower-night and tower-ecology contain manifests, progress, raw races and results.
- scale-run contains the Study 11 manifest, progress, races and immutable checkpoints.
- scale-run/checkpoints/latest.json points to the last committed unit.
  Each numbered directory contains state, payload and their digest receipt.
- scale-run.log records completed units and measured throughput.
- coverage and renders contain derived views when generated.
  The source checkpoints remain authoritative.
- Frontier-guide.html is a standalone rendered snapshot of the field guide.

Raw artifacts currently live on the local machine outside Git. Local
commits are not a remote backup. No upload or second-copy verification is
recorded here. A missing local run folder would leave these compact
receipts insufficient to reconstruct its full traces. Preserve raw runs
through completion and verify an archival copy before retiring the workspace.

To regenerate the portable receipt from the repository root, use

    python -m pokemon.frontier_receipts "$RUNS" pokemon/results/frontier-receipts.json

The receipt omits host names, process IDs and absolute paths. Commands use
PRET for the pinned Emerald source, SIM for the pinned Showdown build,
ART for portraits and NEW_RUN for a fresh output directory. Check out the
recorded producing revision before attempting reproduction. Recorded
deadlines describe original budgets and must be replaced for a newly
authorized run. This index does not authorize another run.

## How much did the searches explore?

The [first two seeds](p11-variables-2000.json) cover 2,000 paired generations.
Each search sends 64 teams into battle per generation. Repeated entries
count toward frequency but only the first observation adds to coverage.
The eight training goals can produce the same EV allocation. We count a
realized member by species, actual EVs, item and move option. Level,
nature, IVs and ability stay fixed for each species. An option can be
available in this catalog without being practical to obtain on a save.

To count full teams, let each species have weight w equal to its number
of distinct EV allocations times its number of move options. Set S to the
sum of the weights. Summing products across ordered triples of distinct
species gives S³ − 3 S Σw² + 2 Σw³ by inclusion and exclusion. Multiply
by five player policies and 136 valid assignments of five nonempty items
and repeatable empty slots. This gives 19,653,108,419,040 possible ordered
teams with players in this catalog. Search traits are excluded.

Run the command below from the games root. Omit the final option to
refresh through the latest complete checkpoint. The output includes
variables.html for species-level counts, variables.csv, variables.json,
variables.png, discovery.png and frequency.png.

    python -m pokemon.scale_variables --root "$PRET" --run "$RUNS/scale-run" --art "$ART" --out "$OUTPUT" --steps 2000

## How representative are prior winners?

Study 11's training bank includes Latios on 62 of 64 teams, its test
bank on 63 of 64. The [ordinary trainer calculation](tower-latios.json)
instead gives a 3.88% chance that a team includes Latios when averaging
uniformly over late trainer IDs 200 through 299. This comparison concerns
opponent composition only. No new battles or win-rate estimates enter it.

The calculation reads [the pinned Emerald source](frontier-rules.md).
For each trainer it enumerates the first two accepted draws and sums the
remaining eligible probability for the third. Each draw starts from a
uniform 16-bit word modulo the original list size. Level 50 rejects IDs
above 849, duplicate species and duplicate nonempty items. The calculation
assumes independent words and excludes prior trainer exclusions, special
opponents and Frontier Brains. The uniform average across all 300 trainers
is a separate diagnostic, not an average across a streak.

    python -m pokemon.tower_exposure --root "$PRET" --species LATIOS --out "$OUTPUT/latios.json"

## Plot review 01 · How much can the charts establish?

Open `plot-review/index.html` under RUNS for the offline gallery. Every
panel has a permanent review ID. S1 and S3 read a common checkpoint.
E1–E4 use the completed checkpoints shown in those figures. The fixed
audits and earlier studies retain their own samples. Earlier S1 windows
remain available via the comparison menu. A review note stays in browser
storage when available. Export or paste it in chat to share it.

**The live curve cannot tell you whether you have a better team.** Each
point is the winner of a fresh contest on a changing selection panel.
The winner benefited from the same rolls used to choose it. The baseline
also uses evolution. Both begin with shared parents, including lineups
drawn from prior winners. Frequent selection does not establish independent
discovery, useful synergy or a higher cartridge win probability.

### Which plots earn their space?

| ID | Decision it supports | Main defect and next change |
|---|---|---|
| S1 | Detect a shrinking population and compare simultaneous winners. | The win gap still compares two selected maxima. Check the held-out paired differences by seed before drawing a performance conclusion. |
| S2 | Decide whether an extra batch near a cutoff is worth testing. | The boundary tie rate cannot reveal the unobserved results of eliminated candidates. Test extra sampling against equal-cost halving. |
| S3 | Reconstruct one winner's build. | Full HP bars are decorative. The portrait budget crowds out the other roster. The 15-generation mean blends different entrants. |
| S4 | Locate unusually long battles. | Timing and action counts cannot explain a slowdown by themselves. Show caps by opposing build. |
| N1 | Identify local gaps in teammate or build coverage. | The modal build and most common partners can come from different entries. Distance counts edits regardless of their tactical value. |
| N2 | Find candidates for a controlled substitution test. | The optimizer chose the combinations. Shared panels inflate comparison counts. Re-run frozen swaps on independent opponents before recommending a replacement. |
| E1 | Track new trios. | Species saturates early. Ordered and unordered curves overlap. Founder draws cause discovery spikes at restarts. Keep recent novelty and label restarts. |
| E2 | Check whether each species received its legal options. | A single appearance counts as coverage. The 19.65 trillion team space is a combinatorial denominator, a poor estimate of progress toward an optimum. |
| E3 | Identify first exposure by variable. | Five plots tell much the same story and log time compresses late changes. Prioritize joint builds and recent diversity. |
| E4 | Identify overused settings. | Returning parents and long-lived survivors get counted repeatedly. Replace trait popularity with paired sibling outcomes and opportunity counts when judging operators. |
| P1 | Choose a local worker schedule. | Three passes and fixed worker-count order cannot distinguish a stable 14-vs-16 advantage from load drift. |
| H1 | Check for a width plateau. | A 13.4–14 scale exaggerates a small selection gap. Overlapping lines obscure the identical widest and random finalists. |
| H2 | Separate a player change from a team change. | Connect the same seed across the four conditions. The unpaired dots hide reversals. |
| H3 | Inspect individual Dome swaps. | Running maxima cannot fall. The fresh interval spans zero. |
| H4 | Find opposing trios that separate finalists. | Anonymous columns obstruct diagnosis. Pick counts miss the effect of choosing an alternative. |
| H5 | Flag suspect attacks and inaccurate predictions. | Separate the two tasks. Damage misses utility, and mean prediction error misses ranking mistakes at the cutoff. |
| H6 | Compare preview policies. | Show actual picks, since the example picked Latios every time. The blind result uses a different task. |
| H7 | Compare search widths in six-on-six. | Different panels prevent cross-format inference. A featured species can be carried by its teammates. |

### How did the selection rounds work?

The first three complete search seeds supply [3,000 paired races](p11-funnel.json)
and 23,664,000 recorded selection games. Both methods play the same panel
in a given round. Candidate sides alternate in pairs, restarting each
round. Finalists have 119 games on side one and 114 on side two.
Starting with 64 entries, the race keeps 32, 16 and eight. Each stage
adds 15, 31, 62 and 125 opponents respectively. The original shuffled
order settles equal cumulative wins. The final eight produce a champion.
Parent selection still retains 32 teams before any retirements.

The first cutoff split a tie in 2,949 enhanced races and 2,936 baseline
races. The final champion tied another finalist in 1,971 and 1,658 races
respectively. These are descriptive counts across dependent generations.
The first-round leader became the eventual winner in 471 and 411 races.
Later rounds also selected that winner, so none is an independent test.
Even the fresh archive represents a narrow population of prior winners.
See the [opponent and cutoff limitations](p11-selection-audit.md).

### How do the local comparisons work?

Each focal species has separate anchors per method. Equal frequencies
use the smallest encoded key. One build step changes an EV spread, held
item or move option. One teammate step replaces one species among the
other two, ignoring order. Connected components link partners that appeared
together with the focal species in at least two of the three starts. The
graph can chain unrelated pairs. All three starts share an initialization
prior. No cluster is evidence of equivalent battle roles.

A direct comparison changes the species in exactly one slot, allowing its
whole build to change. Hold both other compiled teammates, their positions
and the player fixed within an arm's first-round batch. Every eligible
pair supplies 15 matched comparisons on common opponent, starting side
and battle seed. Random choices can diverge later. Exclude a comparison
from both win columns if either battle capped. Count those caps separately.
Neither means both scored zero without a cap, including possible draws.
Panels count distinct seed-generation batches. Contexts count distinct
unchanged builds, slot and player. Many contrasts can reuse one battle.
A bench comparison without a switch command from either candidate is
especially weak evidence of a substitute's function.

The live dashboard is for run health. Its roster can show the current
arm while its history tracks enhanced champions alone. Do not pair them
by eye. Use the common checkpoint in S1 and S3 instead. The historical
Dome and Tower sheets are roster references, not separate replications.

### Data first, then analysis and plots

The primary Study 11 records are the run manifest and numbered checkpoint
payloads, state and checksum receipts. The matching race journal supplies
the card history. Elapsed times come from scale-run.log. Worker timing
samples live in scale/benchmark.json. The earlier plots read the recorded
study JSON in pokemon/results. Art only supplies portraits. Browser notes
and editorial comments never enter scores or analysis.

Run the following from the games root with the recorded inputs available.
The first command builds from scratch. It scans the selection records,
rechecks the fixed audit against its committed summary and recreates
the coverage caches, matched comparisons, neighborhood data and charts.
The second refreshes from verified caches. Both commands leave the run
directory untouched. Each requires three complete seeds.

    python -m pokemon.scale_publish "$RUNS" --root "$PRET" --rebuild
    python -m pokemon.scale_publish "$RUNS" --root "$PRET"

Add `--steps 3000` or another completed step to freeze a selection prefix.
All live panels in one publication stop at the same step. The first three
seeds remain the basis of S2 and N1–N2. S4 uses the earlier 1,400-step
audit and the timing log. A rebuild does not need old PNGs. It does need
the underlying data, matching source revisions and the local art cache
for portraits.

The gallery links plot-review/source.json. Each source-N.json records the
selection range, code and input hashes, producing revisions, panel scopes
and hashes of the generated files. Checkpoint hashes cover the ordered
receipt chain. Rebuild to reread the raw payloads when auditing integrity.
The refresh checks the frozen analysis hashes and reads new checkpoints.
The gallery keeps previous paired plots and appends reviews.jsonl. Other
exports show the latest publication. A receipt alone is not a backup.

To review an iteration, cite the plot ID and checkpoint, the decision
at stake and the evidence that would change it. Keep feedback separate
from the measurements and make changes to the generator in Git.

## Plot review 02 · Activity is a poor proxy for progress

[Four completed seeds](p11-pressure.json) let us distinguish the 64
entries in each generation from its 32 survivors. All results below
describe selection. They are exploratory checks chosen after viewing the
search. The 4,000 generations share lineages and are not independent trials.

* **S1 overstates diversity.** The enhanced search entered six distinct
  unordered species trios in the median generation. Excluding entrants
  tagged immigrant reduces that median to one. Of 21,286 immigrants,
  only 15 survived. In 3,892 generations all 32 survivors had the same
  species trio. The simpler search had 3,485 such generations. The count
  ignores differences in order, moves, training, items and policy.
* **S2 understates the lottery.** In 2,126 enhanced and 2,344 baseline
  generations more than 32 entrants tied for the highest first-round score.
  The initial shuffle determined the entire advancing group. Even a
  perfect 15/15 could miss the cut. Later battles can still differentiate
  those who advance.
* **N2 has little overlap.** The first three seeds supply matched lead
  changes for 609 of 21,736 possible species pairs. A pair seen in both
  arms counts twice in the arm-specific breakdown. Of 639 such rows,
  328 used a single panel. Only 22 occurred in all three seeds.
  Recurrence is a lead for investigation, not evidence of equivalent roles.
* **E1–E4 do not measure confidence.** The enhanced entrants produced
  a median of four distinct win/non-win vectors on 15 common first-round
  games. The baseline produced six. Distinct vectors measure what this
  short panel resolved. They cannot prove identical strategies, and
  common opponents can produce similar vectors even for different teams.
* **The holdout is narrow.** For the 28 unordered species trios in the
  held-out bank, let p be each trio's share of the 64 builds. One divided
  by the sum of squared shares is 6.26. This concentration index describes
  the bank before drawing games. It is not a statistical sample size.
  Increasing the number of rolls on the same bank cannot fix this target.

The baseline won the final selection comparison by 1, 8, 9 and 4 wins
out of 233 across the four seeds. Even this does not isolate the effect
of mating. The methods also differ in immigration, screening, retirement
and transfer. A useful next comparison would test additional games near
ties against the current race at equal cost. A separate test on ordinary
Tower trainers should freeze teams before playing them.

Reproduce the fixed check after generating the three-seed alternate
comparisons. Use a new output file.

    python -m pokemon.scale_pressure --run "$RUNS/scale-run" --out "$OUTPUT/pressure.json"
