# Review 03 · What would change a player's decision?

**Verdict.** The archive measures which team and script combinations the search repeatedly selects. It does not yet support a recommendation about the strongest obtainable Emerald team or which player is better. The [first two reviews](frontier-studies.md) describe the original 18 panels. The gallery now adds four training and player panels. All Study 11 numbers below are descriptive selection diagnostics. Repeated winners and shared panels are dependent.

## The “player learning” claim fails

No battle policy learns during Study 11. The five scripts have fixed rules. A team carries a script ID alongside its three builds. Ridge learns to predict a joint first-round win count and filters proposals. The algorithm can change the team, its pilot, or both. Selecting winners on this joint score is coherent for a player who will use that exact combination. It cannot attribute the score separately to team strength or player skill.

[T4 data](p11-player-audit.json) cover both arms, 1,000 generations each in seeds 1–5. For each eventual winner, count the scripts tested on its identical ordered roster in the same arm's first 15 games. Hold items, moves, realized EVs and the fixed specimens constant. The same roster may have appeared with other players at other times.

| First-round comparison available for the winning roster | Enhanced | Baseline |
|---|---:|---:|
| One script only | 3,899 / 5,000 | 2,651 / 5,000 |
| Two to four | 1,094 / 5,000 | 2,218 / 5,000 |
| All five | 7 / 5,000 | 131 / 5,000 |
| Winner already used Damage | 2,943 / 5,000 | 2,215 / 5,000 |

**The comparison opportunity itself differs by search method.** The baseline tried multiple policies on a larger fraction of its eventual winners. Comparing the two arms' winning policy frequencies confounds opportunity, survival and performance.

Even changing labels may leave actions unchanged. In 67,170 matched baseline Damage–Tactical opening comparisons led by Wobbuffet or Wynaut, the selected first command differed zero times. The shared Counter/Mirror Coat rule runs before policy dispatch in dome.js. Transform and Spore also have shared rules. These counts reuse contexts and do not measure an independent sample of decisions.

Count caps as zero wins in the primary descriptive comparison. Across 153,585 matched baseline games per policy, Damage scored 146,091 and Tactical 144,986. Dropping 2,007 pairs with a cap in either game changes the comparison. These are opportunistic first-round matches, with possible repeats and adaptive sampling. This is not evidence that Damage is generally stronger.

The final Damage-player swap holds a selected team fixed. It estimates switching scripts at deployment. If Damage already won, that comparison is a self-comparison. A different question is whether searching with a stronger player discovers teams that transfer to other players. That requires separate searches.

## Read the cards before trusting the totals

At checkpoint 5,020 the enhanced lineup won 230/233 and the baseline 210/233. S1 showed 87 capped baseline battles across 3,944 games. The baseline champion itself had seven caps, one, one, one and four by stage. Even crediting every one as a win gives only 217. Earlier eliminations could still have changed the finalists. The new S1 separates full-population counts from the latest survivors and champion.

[T1 and T2 audit](p11-training-audit.json) uses the same five completed seeds. Each arm supplies one winner per generation, for 10,000 winner appearances. Shedinja appears 6,812 times. The following groups overlap.

* 2,912 carried Leftovers, Shell Bell or Sitrus Berry. A one-HP Pokémon cannot recover from a nonzero hit. An item can still matter for interactions such as Trick. The healing rationale fails.
* 2,196 invested in Special Attack. The catalog gives Shedinja Shadow Ball, Cut, Leech Life and Scratch. All four use Attack under Generation III rules.
* 1,159 could add Speed without lowering any other stat. The Speed 121 goal is infeasible. The compiler skips it and then tries HP, which cannot increase. At checkpoint 5,020, goal 4 spent only 252 Attack EVs. Goal 0 preserves 133 Attack and raises Speed from 53 to 85. This is a stat improvement, not a proven win-rate gain.
* Across all species and goals, 940 of 1,672 training recipes could raise at least one stat with leftover effective EVs. Some gains are small or irrelevant. Each extra-stat bound spends the same unused budget separately. They cannot be added.
* Wobbuffet or Wynaut held Choice Band in 263 winner appearances. Its Attack boost cannot improve the return damage of Counter or Mirror Coat. Choice lock may still change play. Run fixed-item substitutions before attributing a loss.

The base stat calculation is sound in the checked examples. The serious problem is fitness credit. A strong partner can carry an actively poor set. P11 cannot discover some obvious fixes, such as retaining Metang's level-50 Meteor Mash through delayed evolution.

### Read the normalized charts correctly

Stats divide by the largest value found on that axis across 209 fixed level-50 specimens and eight EV goals. IVs divide by 31. EVs divide by 252, the largest useful per-stat multiple of four. The compiler uses up to 508 effective EVs. Compare spoke lengths on the same axis across builds. An IV of 31 in a useless attack is still a full spoke. Two opposite trained axes can form a straight line with zero polygon area. Never sum the normalized values or rank shapes by area. Use the raw-value and gain table for small differences. Stats exclude item, ability and field modifiers.

T3 instead asks which specific thresholds matter. It uses the [Emerald catalog](../tower_catalog.py), with ordinary trainer IDs 200–299, template IDs through 849 and fixed IVs 21 or 31. Each distinct template and IV combination counts once. The 612 combinations have unequal encounter odds. Speed 53 beats 40 outright and ties two. Speed 85 beats 216 and ties 21. That changes 176 strict comparisons but guarantees no extra wins. Weather, priority, Quick Claw, status and switching remain outside this chart.

## Competitive review of the missing views

This is a review informed by [Smogon's Gen III Frontier records and discussion](https://www.smogon.com/forums/threads/gen-iii-battle-frontier-discussion-and-records.3648697/) and [ADV Speed tiers](https://www.smogon.com/forums/threads/adv-ou-speed-tiers.3659653/). It is not a community endorsement. The latter supplies a presentation convention. Its OU opponents and level benchmarks do not define Emerald Tower.

| Priority | View worth building | Actual decision and required evidence |
|---|---|---|
| First | Threat and switch-in matrix | For each dangerous set, show who can enter on a predicted move, who survives a second hit, who can KO back and what must be scouted. Separate a revenge kill from a safe switch. Reconstruct HP, PP, hazards, boosts, accuracy, crits and abilities. |
| First | Loss replay with one-turn alternatives | Find the first consequential fork in each loss. Reveal only what the player knew. Replay legal alternatives over fresh common randomness and show how often the best move changes. The compact logs alone cannot prove a forced loss. |
| First | Training and evaluation player matrix | Rows identify the script used during search. Columns identify the script at evaluation. Include unchanged-script cells, matched rosters, action disagreements and per-seed differences. |
| First | Tower survival by battle number | Plot survival through battles 35, 49 and 70 with trainer progression, Brain fights and censoring. A stack of independent seven-game blocks cannot answer this. |
| Next | EV breakpoint calculator | Price the cheapest spread meeting named speed, damage and survival constraints. Show tradeoffs and the move or matchup sacrificed. T3 handles only unmodified Speed. |
| Next | Threat coverage after a faint | Remove each teammate and identify newly unanswerable sets. Display remaining counters to weather, status, setup, OHKO moves and evasion. |
| Next | Counterfactual role swaps | Freeze a teammate core, role, lead order and player. Evaluate a replacement against identical threats with participation recorded. A shared win while both replacements stayed benched is weak evidence. |
| Exploratory | Lineage replay and matchup cycles | Animate the rise of a core and its first counter using marked parent and donor edges. Show directed matchup cycles with trial counts. Hide uncertain edges. A force layout is not a measure of functional distance. |

## What to retire, repair or preserve

The [panel-by-panel review](frontier-studies.md) covers S1–S4, E1–E4, N1–N2, P1 and H1–H7. The latest readings change the priorities.

* **S1–S4.** Keep paired gaps, cap counts and advancement ties together. Put the fresh test on a separate page. A rising winner curve and an immaculate portrait are weak evidence. A full HP gauge for a one-HP Pokémon is especially misleading.
* **E1–E4.** Relegate cumulative first sightings to an appendix. E1's novelty spikes align with restarts. E2 and E3 recycle the same marginal coverage data. E4 measures team occupancy, not a policy learning curve. “Stock” describes a move-selection field, not the frequency of the moves actually used. Prefer unique deep evaluations, current survivors, promotion rates and operator opportunity counts.
* **N1–N2.** Keep direct, well-supported contrasts. Show how many distinct panels and actual appearances support each. A connected partner graph can chain incompatible roles. A swap changes an entire build, not just the species name. Do not call candidate alternatives interchangeable.
* **P1.** Keep it in operations. A 10 battles/s gap around 2,300 with three fixed-order repetitions does not justify a general worker-count rule.
* **H1–H7.** The width ceiling, crossed player design and paired opponent outcomes are worth preserving. Drop running-best curves as evidence of improvement. A model's average prediction error is not search regret. Single illustrated rosters are examples, not population summaries. Six-on-six and pick-one results cannot establish transfer across different panels.

### The six earlier paper figures

| Figure | Critical reading |
|---|---|
| [Type chart](../figures/type-chart.svg) | A sound lookup table and exact covering problem. The Gen VI chart cannot price Gen III team choices. Neutral cells need an explicit legend. |
| [Steel/Fairy](../figures/steel-fairy.svg) | The sum assigns every attack type equal exposure. Fairy is absent in Emerald. This is a worked example, not a recommendation. |
| [Ground sensitivity](../figures/ground-defense.svg) | Keep the crossing at 1/8. It is an exact change under a single assumed weight, not an observed Ground frequency. |
| [Six cards](../figures/teams-cards.svg) | The 27% is mixture weight, not win probability. Fixed damaging moves, no items and idealized level-100 specimens prevent practical transfer. |
| [Matchup graph](../figures/teams-graph.svg) | Seven of fifteen equilibrium teams appear. Directed arrows from 20 battles per pair hide uncertainty. A close edge can reverse. Include ties, counts and uncertainty or suppress it. |
| [Ranks](../figures/teams-ranks.svg) | Crossing lines exaggerate small score changes. Ladder use and simulated strength differ. Replace the tangle with labeled rank shifts and unrounded score gaps. |

The [usage result](usage-test.md) is narrow. Equilibrium correlation 0.08 trails availability at 0.40 and maximum base-stat total at 0.59. Pooled rankings cannot establish future prediction. Hold out time periods. The [ranking decomposition](ranking.md) depends on the chosen penalty for immunities. The [starter analysis](score-sensitivity.md) shows why the radar reference must stay fixed. [Kaizo acquisition math](../emerald_kaizo/iv_analysis.md) gives candidates conditional on encounters, not minutes played. The original seven-type proof remains valid on its stated chart. It does not certify movesets or tournament rosters.

## Bugs that can change a recommendation

Independent implementation reviews confirmed four high-priority problems. These are diagnostics of the live version. It remains pinned for comparability.

1. **Wrong estimates against Shedinja.** The generic HP prior in dome_policy.js gives 79 instead of one. Its weather estimate floors one sixteenth to zero. The immunity helper also misses the special Struggle case. Test the actual legal choices under weather, low PP and immunity before trusting the tactical script.
2. **Wrong retaliation model.** The incoming damage path applies the normal base-power formula to revealed Counter and Mirror Coat. Their base power is zero. Their actual threat depends on damage just received. A displayed win does not vindicate the attack choice. Exercise a reflected KO and a safe alternative in the same fixture.
3. **Mating attribution and prediction.** The first donor retained by child deduplication can override the preferred donor when both offer the same replacement. The additive surrogate omits move and item ownership, teammate interactions and panel difficulty. Historical rewards mix admission and survival. Compare predicted gains against real paired outcomes, with the same admission budget.
4. **Recovery and provenance.** A crash after writing results but before publishing completion leaves stale progress and blocks normal resume. Startup failures can consume both recovery attempts before battle replay. The run checks the simulator Git SHA without fingerprinting its compiled distribution. There is no evidence of engine drift here. Add fault-injection tests and a compiled-artifact hash to a new runner.

The five historical damage disagreements have a separate [burn explanation](p2-forensics.md). No new direct read of hidden opponent stats or fresh win labels was established. The continuous proposal RNG per arm differs from the plan's per-purpose wording. Deterministic replay alone cannot validate the intended behavior.

## What to test before adding more evolutionary machinery

These are research proposals. None was used to change Study 11. No new optimization run is authorized by this note.

**1. Separate player transfer from roster discovery.** Keep five scripted evaluation columns. Search under fixed Damage, fixed Tactical and the current joint selector in separate arms, with equal simulation budgets and common seeds. Control the extra search capacity from removing the policy gene by reporting unique rosters as well as battles. Freeze one roster per search before scoring all five columns. Use a fresh trainer-derived test bank, identical side and battle draws, and paired intervals across training seeds and trainer groups. Report action disagreement, cap frequency and losses against each threat class. Differences within a row estimate deployment effects. Differences down a column estimate discovery effects at a common player. A diagonal advantage suggests specialization. [Other-Play](https://proceedings.mlr.press/v119/hu20a.html) motivates the concern about co-adaptation in a different domain. It supplies no Pokémon performance claim.

**2. Give the cutoff more information.** The current round sizes cost 64×15 + 32×31 + 16×62 + 8×125 = 3,944 battles per arm per generation. A first ablation can use 64×31 + 32×20 + 16×32 + 8×101 = 3,944. This tests an earlier allocation of evidence, with 184 games for a finalist instead of 233. Compare on the same fresh evaluation budget. Count top ties, promoted challengers and fresh regret. Only then try extra paired blocks for candidates near the cutoff, debit every extra game and reserve a minimum for finalists. [Kim and Nelson](https://doi.org/10.1145/502109.502111) analyze sequential selection with common random numbers. Their guarantees do not automatically apply to adaptive, dependent, binary Tower panels.

**3. Preserve useful behavior rather than counting immigrants.** Use an independent training probe to describe performance against weather, fast attackers, status and trapping. Keep multiple candidates per behavior cell. Re-evaluate provisional elites on new training panels and charge the archive for every probe. Compare against the same algorithm without the archive. Monitor corrected cell occupancy, entrant-to-parent conversion and held-out loss tails. [Justesen, Risi and Mouret](https://doi.org/10.1145/3319619.3321904) motivate adaptive sampling. [Flageat and Cully](https://arxiv.org/abs/2006.14253) motivate depth per cell in noisy tasks. Too many arbitrary descriptors will create empty cells and new opportunities for selection bias.

**4. Make the opponent distribution explicit.** Keep separate scores for ordinary trainer schedules, uniform species trios, and exploit-seeking challengers. Do not pool them into a headline score. The current archive takes historical maxima, favoring builds with more opportunities for a lucky panel. Freeze candidate eligibility first, then rate candidates on a common reserved training panel. [Balduzzi and colleagues](https://arxiv.org/abs/1806.02643) discuss redundancy in evaluation. A game-theoretic mixture answers an adversarial question, not encounter frequency on a cartridge.

**5. Repair the surrogate before making it more complex.** Compare raw first-round wins against a panel-centered target on a fixed reference set. Add species–item, species–move and teammate-pair features one group at a time. Hold out entire lineages and future training panels for model checks. Log the unseen 168 proposals, admission probabilities and an independently sampled subset for evaluation. The real outcome is fresh performance per battle spent, not predictive error on favored children.

## Reproduction

The gallery generator reads the same immutable paired checkpoint for both radar sheets and the Speed chart. The fixed audits use the first 5,000 paired generations. The policy audit verifies checkpoint digests and reads first-round records. The training audit reads the paired champion journal and recompiles the archived goals. The numerical radar export includes the six ceilings, raw stat vectors, untrained baselines, held items, player IDs and speed reference table. The field named extra gives separate upper bounds from unspent EVs.

    python -m pokemon.scale_policy_audit --run "$RUNS/scale-run" --root "$PRET" --out "$OUTPUT/player.json"
    python -m pokemon.scale_radar --run "$RUNS/scale-run" --root "$PRET" --art "$ART" --out "$OUTPUT/training.json"
    python -m pokemon.scale_publish "$RUNS" --root "$PRET"

Use a new file for each audit output. The [publication notes](frontier-studies.md) explain full rebuilds. Historical results predate the new diagnostics.
