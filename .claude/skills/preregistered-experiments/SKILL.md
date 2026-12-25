---
name: "preregistered-experiments"
description: "Plan, run or audit paid experiments, learned game policies and claims about player behavior. Check sampling, leakage, replies, costs and reproducibility under experiments/METHOD.md."
compatibility: Use with an arclabs561/games checkout for experiments/METHOD.md and the study records.
---

# Preregistered experiments

Read `experiments/METHOD.md` and the specific plan before running or judging an experiment. Apply the rules in force when it ran, and disclose later limitations. Follow the current method for new work. Check separate approval for each paid plan before launching. A review needs no paid rerun.

A deterministic enumeration belongs to `game-solvability-analysis`. Use a participant protocol when the question turns on what a player actually does. Counting losses after a pairs-first move cannot establish how often people choose that move.

## 1. Define what the comparison would establish

- State who chooses, what they see, the scoring rule and the evaluation unit. Agreement with a human guess, turn value against a model and winning a game answer different questions.
- Name the population the claim concerns. A new game may still share players with training. Check leakage through players, partners, prompts and selection of the teacher. Consult the ledger of test sets before calling a split held out.
- Set the primary comparison and practical effect size before inspecting results. Check whether a simpler policy already obtains the supposed benefit. Record additional analyses as exploratory.

## 2. Run within the plan

- Launch with `experiments/hfrun.py` at a pushed commit. It clones that commit, installs one dependency group, runs one module and writes a manifest (commit, hardware, return code, seconds). Outputs go to the private dataset, and summaries go to the game's `results/`.
- Free CPU work that splits into pieces runs as a matrix on GitHub Actions (`.github/workflows/experiment.yml`). Paid GPU work runs on Hugging Face Jobs.
- **Pilot first.** One short job measures speed and setup time, and the main runs are sized from it to fit the cap. Report setup time against run time.
- **Cost.** Each plan states an expected cost and a hard cap. Every job gets a timeout. Language-model calls are metered as the provider's reported tokens times the listed price, because providers return tokens but not cost.
- **Hardware queues.** A cheap GPU can wait over an hour. Switch hardware by a dated amendment written before the main runs, not after.

## 3. Resume without changing the sample

- Before relaunching anything, list the jobs and check the dataset for outputs that already exist.
- Reuse completed replies and rerun scoring locally when possible. After a failed job, identify completed units and resume missing ones. Preserve every attempt and the rule for retaining it; never choose whichever repeat scores best. A deliberate repeat needs an amendment and a separate analysis.
- Commit work in small pieces, so a lost session loses little.

## 4. Replay the actions before believing the score

- **Agreement test.** A learning environment must agree with the repository's own rules engine on legal moves and scores over thousands of random games before any training. Replay the evaluation games in the reference engine.
- **Behavior audit.** Report what the agents do, not only their scores: who hints, plays and discards, and how often an option is picked by its position in a list.
- **Shortcuts.** A policy trained to pick from a list learned to pick the first item. Shuffle option order, and check the share of picks by position.
- **Repeat check.** When the approved plan includes repeated calls, measure how often the same prompt at temperature zero changes the action. Check saved repeats first.
- **Early stops.** Score only the moves actually present in a reply. End the turn at the first wrong guess when the rules require it. Test an empty reply, a short legal reply and a wrong first guess against the rules engine.
- **Empty replies and fallbacks.** Count invalid, truncated, empty and valid replies separately by split. Distinguish a fallback from a valid choice of the baseline action. Verify that their weighted contributions recover the full-sample score. Show valid-only results as a selected subset; they cannot establish what an uncapped model would do.
- **Sensitivity.** Rerun the analysis with key constants halved and doubled. Analyses added after seeing the test scores are labeled exploratory.

## 5. Check uncertainty and dependence

- Pair arms on the same boards, deals or seeds when comparing like cases. Estimate uncertainty
  from the paired differences. Positive covariance reduces their variance relative to independent
  draws. Negative covariance increases it.
- Independent replication needs separate random streams. Reusing seeds can help isolate a paired difference, but supplies no independent replication.
- Never choose a seed by its result. Use fixed seeds (0, or 1 to 5) and print them.
- Resample the units that were independently collected or trained. Report dependence between games with shared players and the spread across training seeds. An interval containing zero does not establish equivalence; use the plan's margin or state the differences still allowed.

## 6. Retain enough evidence to replay the result

Keep one row per arm and evaluation unit, such as a board, deal or turn. Retain stable IDs, inputs, actions, unrounded scores and seeds. For model calls, record the provider, reply hash and cost. Use null for unavailable fields.

For Codenames, use `SCHEMA`, `record`, `write_parquet` and `load` in `codenames/diagnose_records.py`. Keep raw replies and per-turn records in approved private storage. Older records lack fields. For example, `codenames.diagnose_c3` recovers the absent C3 clues from saved weights and checks the picks against recorded values.

Use `codenames.diagnose case` to replay a board. Check the chosen clue under the actual rulebook. In C10, “residency” passed the substring test with RESIDENCE on the board. A stricter test flagged 28% of population picks and 7% of first choices (see `codenames/results/diagnostics/legality.md`). A common filter can favor one policy. Check the paired difference on boards where both pass, and report that subset separately.

## Constraints

- Commit aggregates only. Per-item strings derived from a dataset whose license is unclear can reconstruct it, and a pushed commit stays reachable by its SHA even after a rewrite.
- Record the license of every dataset and model in the README before the first run.

## Completion and composition

Finish when retained records reproduce the reported comparison, exclusions and costs,
and the conclusion states its population and remaining uncertainty. A cheap rerun does
not repair a reused test set. Keep an inconclusive result when it is what the data support.

Use `game-solvability-analysis` for exact bounds on reachable scores and legal strategies,
`pytudes-style-analysis` for exploratory notebooks, `mathematical-exposition` for the
argument and `results-readme` for the public summary.
