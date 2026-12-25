# Pokémon Battle Frontier cheat sheet

**What are we trying to find?** The strongest team a dedicated player could assemble for a given format, preparation budget and skill level. We have promising simulated teams. The one-save optimum and its preparation cost are open questions.

**What would I try first?** For the solo Tower, compare [the 1,024-attempt finalists](p80.md) and [their lead orders](p81.md). For a baseline algorithm, keep standard evolution with look-ahead for final decisions. [P101](p101.md) did not establish an advantage for the revised method. No study proves a globally best attainable team.

## 1 / Reading the screen

**What does P11 mean?** Experiment plan 11. A seed is a reproducible restart. A generation is one round of proposing, battling and selecting teams. Pokémon generation III refers to the game rules, independently of the search generation.

**What are P0 to P4?** The original player roadmap reused the letter P. P0 chooses a random legal action. P1 aims for immediate damage. P2 adds tactics. P3 would search future turns and model opponents. P4 would learn by self-play. The study numbers and player levels are separate.

**What does 225/233 mean?** A finalist won 225 of the 233 battles used to select it. That score helped choose the winner and can be optimistic. Read the faint lines as individual generation scores and the bold lines as trailing 15-generation means. Each generation draws another opponent panel.

**What do IV, EV and Stat mean?** IVs are innate values from 0 to 31. EVs represent training. Stat is the resulting battle value after level, base stats, nature, IVs, EVs and rounding. HP is starting health. Atk and Def are physical, SpA and SpD are special, and Spe controls speed. The move badges show types. The cards show raw stats and moves, without a universal rank.

## 2 / Which battles count?

**What is Showdown?** Pokémon Showdown is the open-source battle simulator running locally. It resolves legal actions, damage rolls, weather, abilities and status. Our player chooses actions. Our experiment chooses teams, opponents and scoring rules.

**Why Emerald?** It fixes the pool and Generation III rules. Move type determines the physical or special category. A Generation IV Frontier would need separate rules and acquisition data.

**What does singles mean?** One Pokémon is active on each side. Tower singles uses an ordered team of three. Study 11 fixes every specimen at level 50. Study 5 also tested level 60. Six-on-six singles was Study 7.

**Can I pick just one?** Yes. Study 8 tested blind one-on-one and secret pick-one-from-three after preview. Both were custom modes. One imperfect Latios won 56/56 fresh blind games against 43 distinct species. That is a small panel.

**What about the other facilities?** The [island pilot](island.json) includes all seven facilities and lists approximations for each. The Factory uses rentals. These pilots do not establish which teams transfer across facilities.

**What does a streak count?** In P101 it is consecutive wins before the first loss, draw or timeout, up to 70. The team heals between wins. Trainer pools change in blocks of seven, with Anabel at 35 and 70. Our trainer scripts approximate Emerald. We exclude apprentices and record mixing. P11 instead scored individual encounters against archived winners.

## 3 / What can I actually obtain?

**Why 209 Pokémon?** Start with 220 across solo Emerald choices, then 212 on one save. Remove Kyogre, Groudon and Rayquaza for Frontier eligibility. The catalog chooses Mudkip, Latios and Delcatty. It allows an in-game NPC trade and breeding with Ditto. External trades, events and cloning are excluded. Counts for other games require the same filters.

**Are imperfect IVs allowed?** Yes. Study 11 fixed a specimen by species during selection. Later studies sample another specimen as a unit. [P102](p102.md) changes one innate value or training allocation to measure sensitivity. [P106](p106.md) crosses high and low values of all six IVs. The controls are hypothetical and cannot serve as capture instructions.

**What does background change?** Level and nature affect final stats. Training can redirect EVs to offense, bulk or a speed target. The decision rules use these stats to different degrees. Ability, status, item, weather and the matchup also change what works.

**Can I reproduce the exact roster on a cartridge?** Unproven. We check species, duplicate items, selected move sources and simulator legality. We still need encounter correlations, acquisition attempts, reset and breeding costs, training time and a joint inventory of scarce items, TMs and tutors. Roaming encounters cannot be rerolled just by finding the same roamer again. Delayed evolution can unlock omitted moves such as level-50 Meteor Mash from Metang.

## 4 / How the evolutionary algorithm works

**What is an individual?** One ordered trio. Its members carry species, level, gender, ability, nature, IVs, EVs, moves, held item and friendship. Level can be fixed and friendship derived. Calculated stats are outputs. [P104](p104.md) also gives each team a mate preference, separate from battle identity. Earlier Study 11 carried a player script and used a smaller catalog of builds.

**Flat or hierarchical?** The roster is hierarchical. Selection operates on whole teams, mating can exchange one complete build and mutation can edit one field. A flat feature vector helps predict promising proposals. A separate tournament of Pokémon followed by a tournament of teams would be a different experiment. It might discard useful specialists too early.

**Do we start randomly?** Earlier pilots used random founders. Study 11 starts both arms with the same 32 teams. Sixteen draw from previous winning lineups and sixteen from the broader pool. The old winners include repeats, so some lineups receive more initial weight.

**Can I see a real random team?** Seed one, generation one admitted Dustox with Leftovers, Relicanth with a Sitrus Berry and Wurmple without an item. This random entrant used Tactical Safe, went 0/15 and was eliminated. The enhanced winner that generation was Latios, Glalie and Octillery at 89/233.

**Are we using NSGA-II?** No. The current objective is wins. NSGA-II could preserve tradeoffs among wins, cost and reliability once acquisition has an explicit price. A Pareto frontier would show which teams offer more wins only by spending more time.

**What is fitness?** P108 scores teams by wins in a row on two practice lists. A fresh test follows selection. Study 11 counted individual battle wins. Each arm races 32 incumbents and 32 challengers. The 64 entries play 15 games each. Half advance for 31 more, then 16 get 62 more, then eight get 125 more. Wins accumulate. Ties follow the initial shuffled order. Each arm spends 3,944 games and retains 32 parents.

**What changed in Study 11?** Species, lead, item, move choice, training goal and player can change. Crossover combines parents. Some attempted changes produce duplicate or invalid children and are rejected. Nature, ability and initial IVs stay fixed by species.

**Do we use DEAP?** [P79](p79.md) checks DEAP and PyGAD in an isolated script. The Tower studies run our own Python operators.

**What did sklearn do in Study 11?** Ridge regression learns from recent first-round outcomes and screens proposals. Simulated wins determine survival. Current additive features lose some detail about who holds an item or knows a move. Pair interactions and direct synergy tests are still needed.

**Can teams choose mates, age or transfer genes?** Yes. Enhanced evolution inherits mate preferences and a probability of mutating a mating child. Donors can be behaviorally near, far, complementary, random or preferred by Ridge. Similarity uses results against 15 shared opponents. Lexicase favors specialists by filtering on shuffled opponents. The champion is protected. Up to four older survivors retire. A rolling archive transfers builds from earlier teams. This models horizontal transfer without a separate virus population.

**What is the control?** Study 11 compares enhanced evolution against simpler evolution with mutation, crossover and Ridge screening. Both get the same battle counts. P101 includes independent draws as a separate comparison. The enhanced arm adds immigrants, transfers, sibling comparisons, adaptive operator weights and retirement. A difference cannot identify which addition caused it.

## 5 / Player intelligence and realism

**Are we co-optimizing the player?** That depends on the study. The battles in P102–P108 used the fixed historical P70 player. P105 only enumerated teams. Study 11 did select a player. A team there carries a script choice. Power uses a move heuristic. Damage estimates immediate damage. Tactical considers survival, switching and selected setup or field effects. Safe and Bold vary thresholds. The scripts include special cases. This is discrete policy selection, without reinforcement learning or learned battle weights.

**Is look-ahead learned?** It samples plausible hidden teams and plays moves forward with hand-written rules. See [the matched player comparison](p100.md) and [the implementation](../search_player.js). A separate [trained network](p58.md) improved over initialization but trailed the script. The [player notes](player-research.md) cover external models and their limits.

**How can we separate team and player strength?** Freeze the team and swap the player. Then keep the player and swap the team. Study 11 retests each finalist with its selected player and the common Damage player. A further independent-IV comparison tests sensitivity to specimens.

**Why do two tactical players disagree about Counter?** The historical player dropped the fixed-damage rule when it estimated a reflected hit. The tournament player named `gen3` now keeps that rule. Against a repeated level-50 Seismic Toss it estimates 100 damage with Counter if the user can survive the hit. This is still a prediction. The opponent can choose a different action.

**Does weather work?** Showdown resolves weather. Tests exercise rain, sun, sand, hail, abilities, hazards and screens. The player can still reason badly. An early script misestimated Shedinja. The current rule player recognizes its one HP. Power and Damage do not switch voluntarily out of bad matchups. Paralysis can round speed differently in Showdown and Emerald.

**What happened to the five damage disagreements?** All five Study 2 hits replayed correctly under burn. The old checker forgot persistent burn when the attacker returned after switching and compared against unburned rolls.

## 6 / Results by study

**Studies 1 and 2 — type theory and switching.** Species counts ranked usage better than the type equilibrium in the tested Gen IX data. Switching changed the exploitability of the full-battle mixture. Neither result directly ranks Emerald teams.

**Studies 3 and 4 — Dome.** Evolution went from 30 to 39 wins in 48 selection games. Fresh scores were 74/96 versus 64/96 random. The paired 95% interval for the difference spanned −2.1 to +22.9 percentage points. Ridge predicted scores more accurately than the constant baseline in the grouped check.

**Studies 5 and 6 — player and width.** At level 50, joint selection averaged 38.4/56 versus 35.8 initially, with substantial uncertainty. At equal budgets, widths 16, 64, 256 and 1,024 averaged 42.2, 47.0, 51.2 and 51.4 fresh wins out of 56. Random also scored 51.4. The widest search chose the same winners before producing offspring. More breadth helped initial coverage, but the short selection panel saturated.

**Studies 7 and 8 — alternative singles.** In six-on-six, width 16 averaged 48.6/56 versus 48.0 random. With preview and one pick, width 16 scored 51.2/56 versus 42.2 random. The formats used different panels. Comparing their scores does not isolate a format effect.

**Studies 9 and 10 — longer runs.** Study 9 had tie-order and Levitate issues. Study 10 corrected them and tested inherited preferences. Enhanced evolution scored 99.02% versus baseline 99.27% on the fresh synthetic panel. The paired interval included zero. Those opponents left little room for improvement.

**Study 11 — archived opponents.** Completed 20 paired runs of 1,000 generations. Against the shared archive, the enhanced method won 93,759 of 98,000 games and the simpler method won 93,843. The comparison concerns two ways of evolving teams. Neither the benefit over random draws nor the chance of a cartridge streak follows from it. See the completed local scale-run/results.json and the [selection audit](p11-selection-audit.md).

## 7 / What could mislead us in Study 11?

**Is the sample biased?** Yes. Latios appears in 62/64 training and 63/64 held-out builds. The splits share no unordered trios, yet the 64 test builds represent just 28 trios. Three trios occupy 39 slots. Power or Damage runs 58/64 test builds. This measures performance against a concentrated archive of prior winners. It cannot estimate the average Emerald trainer or a human player.

**Did the algorithm run as intended?** A recount of 11,043,200 selection battles matched recorded standings. Eighteen sampled arm transitions replayed exactly, including the seed boundary. Replay confirms reproducibility. The implementation uses a continuous random stream per arm for proposals, despite the plan specifying separate streams by generation and purpose.

**What else did the audit find?** Equivalent child builds retain the first eligible donor before preference scoring. That favors earlier donors when several carry the same build. A finalist also plays 119 selection games on side one and 114 on side two. Both arms share the split. The fresh 4,900-game schedule balances sides.

**Why worry about long battles?** A battle still unresolved after 100 turns scores zero wins. In the audited prefix, 96,303 baseline battles hit this limit versus 53 enhanced. All involved two archived opponents. Resolving the caps differently could change at least one selection cutoff in 972 baseline generations versus one enhanced generation. Those are possible changes, not observed reversals.

## 8 / Reading the plots and budget

**What percentage have we searched?** There are 209 species, 21,736 unordered pairs, 1,499,784 unordered trios and 8,998,704 ordered trios. Species coverage reached 100% by paired generation 66. These counts exclude changes in training, item, moves and player. Proposal-only candidates and opponents do not count.

**What is marginal coverage?** New trios shows first-time ordered lineups per 100 entries over the previous 25 generations. Team frequency counts the share of entries containing a species, including returning parents. Summing inclusion percentages over all species gives 300% because each entry has three members. A popular species can be common because it was seeded often or because it survived.

**What is the budget?** Study 11 allows 159,132,000 scored battles, 14 local workers, up to 48 hours and $0 in paid compute. It saves a checkpoint after each paired generation and final evaluation unit. The timing pilot measured 2,322 battles/s with 14 workers and 2,312 with 16 at their best tested schedules. Live rates vary with battle length and machine load.

**Do opponents evolve too?** Study 11 freezes two banks of earlier winners. They retain their recorded builds and players. No opponent learns during this run. [P49](p49.md) later evolved challengers against fixed and changing practice opponents in separate level-100 competitions.

**Where can I check the evidence?** In the games repository, experiments/plans contains the study protocols. Under pokemon/results, see p2-forensics.md for damage, dome.md for early selection, frontier.md for formats and width, mating.md for methods and references, and p11-selection-audit.md for cutoffs. The local study folders contain the manifests and raw results.

**What is still unknown?** The strongest attainable roster, preparation versus performance, transfer between facilities, independent player skill, stability across real catches, synergy and exploitability by new challengers. A fair next test would use independently sourced Tower trainers, balance opponent policies and trios, repair donor attribution and compare turn-limit treatments before scaling further.
