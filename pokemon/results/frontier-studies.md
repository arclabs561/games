# Frontier study records

The plans, code and compact results belong to the games repository.
Start with this index when resuming the research. The [method](../../experiments/METHOD.md)
sets the preregistration and reporting rules. The [field guide](frontier-cheat-sheet.md)
answers the project questions.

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
