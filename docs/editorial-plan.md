# Games research and editorial plan

**Proposal · December 2026 · Based on `3859ae2`**

All 18 studies on `main`, including the seven notebooks. Review the priorities after the first corrections. Revisit Codenames as soon as its original pilot replies turn up.

**First, fix Egyptian Ratscrew.** The notebook predicts a steady chance that the next card ends the game. Its own six-card deck gives two consecutive cards on which ending is impossible, every six cards, forever. A short proof explains both the error and why the graph looks so convincing.

### Order of work

| Pass | Work | Ready to move on when |
|---|---|---|
| Cut · Before expanding | Remove obsolete cases and checks. Separate exploratory files from evidence. | The named readers still work in a clean checkout and a deliberately wrong result fails. |
| 1 · Correct | Ratscrew, Codenames, Boggle, FreeCell and Pokémon | A test catches each misleading claim, or the missing evidence and the limit it imposes are explicit. |
| 2 · Explain | Boggle, Pokémon, Erase, Maps and the puzzles | A reader can try one example, predict a result and check the reason by hand. |
| 3 · Measure | Partners, ratings, dice, decks and trading | The comparison names the decision, the alternative and the observation that would change the advice. |

**First change.** Add the six-card check to [the termination tests](../tests/test_egyptian_ratscrew_termination.py). Correct the notebook and the description of the rate together. The other studies can proceed independently. Hold the Codenames human comparison until its benchmark is sound.

### What earns a place

Keep the player's question and the smallest example that makes a plausible answer fail. Then give the explanation a skeptic can check. Name the rule, information or sampling choice that changes the answer. End with what the player should do differently, or say why the evidence gives no advice yet.

The boxes below track proposed changes. The [open questions](../OPEN.md) remain the research inventory. Reproduce review calculations in the repository before presenting them as maintained results. Start the cleanup alongside the first corrections. Keep removals in separate changes so each can be reversed on its own.

## Cut · What should leave the repository?

**Delete obsolete material. Untrack useful local output when the project can do without a shared copy. Keep the evidence needed to challenge a result.** These are proposed dispositions. No removal is part of this plan update.

### Delete first

- [ ] **The eleventh Codenames case.** Delete `codenames/results/diagnostics/cases/c10-041.md`. Rescoring in `18fabd6` replaced board 41 with 243 in the published ten. The directory kept both. The [generator](../codenames/diagnose.py) writes the new selection and the [test](../tests/test_codenames_diagnose.py) only checks for missing pages. Compare the exact filename set with the first ten entries of [the ranking](../codenames/results/diagnostics/disagree.json). An extra page must fail too.
- [ ] **The local ROM narrative.** Remove “ROM identity review” and the remaining local-file assumptions in [the Emerald Kaizo notes](../pokemon/emerald_kaizo/lab_notes.md). Commit `2fc19fc` withdrew the local fingerprint. Keep the probability model, documented inputs and specific unknowns about encounters. A reader should be able to tell which data the calculations actually use.

### Replace the check, then remove the old files

- [ ] **Start with Spot It.** Retire `tests/test_spot_it_readme.py` and `tests/readme_moves/spot_it.txt` as a pair. Changing “on the 55 cards” to “on the 57 cards” passed the old number check in memory. Both numbers occur elsewhere. Even `0084142` from a citation URL is protected. Tie the opening to the computed deck and deletion counts. The wrong deck size must fail and a changed link must pass. Update the [description of the check](../spot_it/results/README.md).
- [ ] **End the same migration check for Hanabi, Pokémon and Yahtzee.** Retire their three `tests/readme_moves/*.txt` lists once tests cover each headline. Keep Hanabi's actual deal count and Yahtzee's repeated-face and bonus checks. Move the number parser still used by [the Yahtzee test](../tests/test_yahtzee_target.py) before retiring [the shared helper](../tests/readme_moves.py). Test a swapped result, a new valid result and an edited citation.

**How to check a cut.** Search the current tree for direct references, filename patterns, imports and published links. Read the commit that introduced it. In a disposable checkout, leave out the candidate and run its readers, generators and tests. Delete a stale file. Untrack a useful local product with a narrow ignore rule. If the result cannot be reconstructed, keep its record.

## Cut · Which outputs deserve a shared copy?

### Untrack selectively

- [ ] **Keep local Codenames runs out of Git.** Drop `--out` from the [RL example](../codenames/results/README.md). It currently overwrites a historical result. The command already prints JSON. Preserve `codenames/results/rl-potion.json` and `rl-qwen.json` as evidence. Their held-out gains round to 0.17 and 0.30, the original values quoted in [C3](../codenames/results/c3.md). Test that following the example leaves Git clean.
- [ ] **Untrack routine C10 case pages once readers can regenerate them.** Keep two contrasting examples, boards 209 and 230, with opposite signs of disagreement. Make the other eight available through `uv run python -m codenames.diagnose case C10 <board>` alongside [the table](../codenames/results/diagnostics/disagree.md). First reproduce all ten from a clean checkout. Replace the eight links, change the generator's default output and test the retained set and the commands. Until the data and model dependencies work, keep all ten current pages. Never ignore the directory containing the two published cases.

### Cut maintenance even when the files are small

- [ ] **Codenames summaries.** Retire the hand-maintained “Short answers” block in the results index once each unique interval and caveat is in its experiment note. Keep one linked index. Compare interval endpoints, populations and units before and after the move.
- [ ] **Tenzi demonstrations.** Cut the unrelated weighted-die Gumbel example from [the simulation](../tenzi/monte_carlo.py) unless it answers a Tenzi question. Preserve the fixed-face simulator that [the test](../tests/test_tenzi.py) calls. Update the README and run both the fast example and the strategy test.
- [ ] **FreeCell graphic.** Solver B left 14 deals out of `freecell/results/least-cells.svg`. Use the reconciled survey for the main chart. Retain the earlier view only for a direct comparison. Regenerate the caption and test the counts. Keep the original records.

### Keep deliberately

The 797 tracked paths total about 38.5 MB before compression. Only two pairs match byte for byte. Two empty files mark Python packages. Two Z3 scripts each need a lockfile. All eight PDFs are linked publications with rebuild checks.

Keep the Boggle dictionaries for comparison and independent solvers for verification. Maps reads the older Pokémon CSV. Yahtzee's `cards.py` reads the search logs. Keep Hanabi's run records and notebook figures. A machine's global ignore file also matches the six shared skills. The project deliberately tracks them.

## 1 · Correct the claims

### Egyptian Ratscrew · Can the game end on the next card?

- [ ] **Give the exact counterexample.** Deal two 2s, two 3s, a jack and a queen uniformly to two players. Flip a fair coin for each slap. Use the [game's stopping rule](../egyptian_ratscrew/termination.py). After 19 cards, the chance of still playing is 19/1,440. Six cards later it is 19/2,880.
- [ ] **Prove the pattern repeats.** Propagate exact fractions over the 1,528 reachable positions. For each unfinished position, its probability after card 25 is half its probability after card 19. Check all entries, including zeros. The transition rule is linear. Applying it to half the probability gives half the next probability, so the pattern repeats.

| Next card | 20 | 21 | 22 | 23 | 24 | 25 |
|---|---|---|---|---|---|---|
| Chance of ending, given play continues to that card | 4/19 | 0 | 0 | 1/5 | 1/8 | 2/21 |

- [ ] **Fix the interpretation.** In the [notebook](../egyptian_ratscrew/egyptian_ratscrew.ipynb), replace the claimed one-card limit with the six-card cycle. Plot the six phases beside the smooth trend. The sixth root of one half, about 0.891, describes survival averaged geometrically over a cycle. Theorem 1 gives an upper bound. Keep the apparent steady rate for 52 cards labeled as simulation.
- [ ] **Check the estimator too.** The pooled rate counts endings divided by all subsequent cards played. After card 20 its exact target here is 15/154. Divide survival at 20 by twice the sum of survival at 20 through 25. Compare the simulation with that target. Correct “under 0.003” in the challenge section. The king and ace rows report 0.0035.

### Codenames · What if the guesser stopped?

- [ ] **Fix Part B before comparing people with models.** For “trooper, 2,” try SOLDIER and stop. The historical scorer can append ROOM, the assassin, turning +1 into −8. Add that regression to [the pilot tests](../tests/test_codenames_human_pilot.py). Preserve the corrected [main C11 replay](../codenames/results/c11.md) and the separate scoring of actual human picks.
- [ ] **Recover or qualify the benchmark.** For 80 items per model, match the historical cells, rescore only named words and rebuild the 40 paired board differences and intervals in [the pilot](../codenames/human_pilot.py). Without original replies, label the comparison unresolved. Under the short-reply model the pooled difference can range from −0.388 to +0.025. These bounds describe missing information. They carry no confidence level.

## 1 · Bring the notebooks up to date

### Boggle · Which questions are still open?

- [ ] **Reconcile the ending.** The [notebook](../boggle/boggle.ipynb) asks if any 5 by 5 board can beat 10,112. The [results](../boggle/README.md) already give 10,397. Rescore both boards with `enable1.txt`, the three-letter minimum and the same scoring. Preserve the proof that no single change helps the first board. Leave global optimality open.
- [ ] **Separate what the sample suggests from what is proved.** Link the [exact counts](../boggle/word_probability.py) for three faces and shorter Qu cases, including TOE at 19.0966%. Longer words still have bounds. Explain why a guarantee for one word does not rank a list selected afterward. A simultaneous bound over the whole fixed dictionary can cover that selection.
- [ ] **Preserve the old question.** The 2016 notebook (`8407a72`) asked which words opponents might miss and whether the best boards have 40% vowels, as a friend suggested. The old graph divided each group's total by all boards. Compare means within each vowel count, as the 2026 rewrite does. The intervals for six and seven vowels overlap. Avoid crowning a winner. Date Hall's theorem to `e794d2a`, November 2026.

### Pokémon · Can gaining a choice hurt?

- [ ] **Test the meaning of coverage.** In [the scoring code](../pokemon/scoring.py), Ground scores 6. Adding Normal drops it to 2, even though it now hits Flying and can still use Ground against Rock. Preserve the historical score as an illustration. For a player free to choose, use the best available multiplier against each defender. Test that adding an option never lowers any of those values.
- [ ] **Show how fragile “best defense” is.** One hit of each type costs Steel/Fairy 13.25 and Steel/Flying 13.5 in total damage multipliers. One more Ground hit makes those 15.25 and 13.5. Publish both rows. Test measured attack frequencies before recommending a typing.

### FreeCell · Count what both solvers checked

- [ ] **Reconcile the [survey](../freecell/report.py).** The original survey records 64,457 lost deal and cell-count pairs. Both solvers explicitly record 64,386 of them as lost. Show the 71 remaining pairs by cell count, distinguish later reruns and keep the agreement claim limited to the overlap. Recompute both sets. Test the difference.

## 2 · Give the reader a proof

### Boggle · Why can you spell CUP and CAKE but never CUPCAKE?

- [ ] **Add the harder example after FAKE and JAZZ.** On New Boggle cubes, only three dice show any of C, P or K. One can supply C, another C or P, the third P or K. Every three of the four required positions C, C, P, K fit. All four cannot. Check the four deletions and the full word on the new cubes. Build a board for the full word on the classic set.
- [ ] **Explain why Hall's test suffices.** From a stranded letter, visit its possible cubes, their current owners and their alternatives. A free cube lets you move assignments back along the chain. Otherwise the visited letters outnumber the visited cubes by one. Once assigned, lay the cubes along a winding path. This answers whether *some* shake works. A particular board still needs adjacent letters.
- [ ] **Turn anagrams into a prediction.** Reversal preserves every path. Rearranging TEA, ATE and EAT preserves the expected path count under fair placement, yet their board probabilities are about 17.67%, 17.25% and 16.71%. Derive the common expectation from 408 directed paths. Show a board with repeated paths and score each word once. Verify all three rates against the exact counter.
- [ ] **Give “unseen” two meanings.** On 15,000 boards, 119,548 possible words never appeared. The review check found 0.723 such words per board on the next 1,000, against 0.735 predicted. Freeze the vocabulary at each cutoff. Compare Good–Turing for new appearances and Chao2 for missing vocabulary across independent seeds and lengths. Count boards as sampling units.

### Pokémon · Why seven attack types?

- [ ] **Show the lower bound before the search.** Take Normal, Electric, Water, Psychic, Bug, Dragon and Fairy as single-type defenders. On the Generation 6 chart, their weakness lists are pairwise disjoint. No attack covers two of these defenders. Even if the other eleven vanished, six attacks would still fall short.
- [ ] **Match the bound.** Dark, Electric, Fighting, Flying, Ground, Ice and Poison cover all 18. Print the seven weakness lists, check that none overlap, then verify this cover and recover all ten minimum covers in the [notebook](../pokemon/pokemon.ipynb). Removing one member of a particular cover alone cannot exclude a different six.

## 2 · Show when the answer changes

### Erase · Should I take the obvious pair?

- [ ] **Lead the classroom explanation with the nine.** Hold 1, 2, 3, 4, 7, 8, 9. The center shows 6, 7, 8, 9. Spending the 1 on the center 9 strands the 9 in hand. Take the three hand pairs first and use the center 6 for the 4. Under the [printed rules](../erase/docs/rules.md), prove this always minimizes leftovers by treating each complementary pair separately. Include two fives and the reusable center.
- [ ] **Change one rule at a time.** Keep the hand and put four fives in the center. Pairs alone leave the 4. With addition, subtraction and multiplication, use `(1+9) + ((2+8) − (3+7)) × 4`. All seven cards disappear. Explain why that zero works for any spare. Put 96.02% stuck under printed rules beside one in 204,722 under the extension.
- [ ] **Measure what wins.** Reproduce the review's two-player, five-round calculation with fresh deals and a shared center. Hand pairs first wins about 69.4% against taking all center matches first. Count ties separately. Check small hands by exhaustive play and the weighted totals by simulation. These are artificial opponents.
- [ ] **Review the proposed hand proof separately.** Audit both exceptional families and `1 6 6 7 7 7 7` against the [independent checker](../erase/verify_certs.py). Keep both sets of certificates as independent checks. In the 24 Game and Countdown examples, state which fractions, negative values and unused numbers are legal.

### Maps · Which shelf would you keep?

- [ ] **Prove the best worst jump.** For the 139 CSS colors in Oklab, black needs a neighbor. Its nearest is midnight blue, about 0.322 away. The [self-organizing map's order](../maps/results/maps.json) attains that bound. Verify every color appears once, then compare the largest step with black's nearest distance before rounding. The least-total order puts black first and midnight blue 135th. Its worst step is 0.407.
- [ ] **Make the four notebooks answer different questions.** In [shelf](../maps/shelf.ipynb), compare total and worst jump. In [JL](../maps/jl.ipynb), compare distortion with changed clue picks. In [SNE](../maps/sne.ipynb), show why preserving one close neighbor can lose the wider group. In [SOM](../maps/som.ipynb), report how tied positions change the rankings. Repeat on the same data and seeds, and say which decision each measure supports.

## 2 · Make the puzzle explain itself

### Drive Ya Nuts · Was the designer lucky?

- [ ] **Ask how the box was filled.** Reproduce three chances of uniqueness from [the same table](../drive_ya_nuts/exact_counts.csv). Draw seven distinct pieces uniformly and get 5.35%. Draw a solvable set uniformly and get 78.6%. Draw a completed arrangement uniformly and get 60.9%. A puzzle with ten solutions gets ten tickets in the last draw. Show the denominators and count rotations consistently.
- [ ] **Keep the original seven-hexagon sketch.** Trace the 2016 question to today's enumeration. Present a representative of the 360 sets with 20 solutions. Check the renaming and center counts, then explain by hand why the consecutive piece stays outside in that representative. Credit [Taylor's enumeration](https://gist.github.com/pjt33/54c97c5fca7e872cfb2dcd003f9b1728) allowing repeats. Leave human difficulty and manufacturing practice open.

### Egyptian Ratscrew · Can either slap winner escape?

- [ ] **Build the next paper around the nine-card deal.** Lead with J 2 4 6 7 against 2 3 5 J. Under the [pair and sandwich rules](../egyptian_ratscrew/README.md), reduce play to two layouts by renaming ranks and seats. Replay both slap winners from each layout. The four traces must return without a finish. Then allow slaps on runs of four. Show the escape at 2 3 4 5. A full-deck search must check every possible slap winner.

### FreeCell, Mastermind and Spot It · What would count as progress?

- [ ] **FreeCell.** In [27708](../freecell/README.md) with one cell, every card can move in some line. No line wins. Find two necessary moves that cannot coexist or a short invariant that explains why. Check each proposed obstruction against reachable positions. Label the four published but locally unfinished verdicts as replication.
- [ ] **Mastermind.** After 1123, 1415 and 1256 each return one exact and one misplaced, six secrets survive. Show that the impossible guess 1161 separates all six while no survivor does. Replay [both trees](../mastermind/results/optimal.json) on all 1,296 secrets and show how 27 changed outcomes net one extra guess. Reserve claims about Fallout for recorded screens.
- [ ] **Spot It.** Let readers rebuild two missing cards from symbol counts. Keep [the reconstruction](../spot_it/README.md) as a teaching proof with prior credit. Check a named edition only with a usable card list. Verify that every pair shares exactly one symbol before identifying the missing cards.

## 3 · Test advice against what players know

### Codenames · Would the clue actually help my partner?

- [ ] **Compare against asking for one word.** On exploratory C3 boards that simple rule captured about 97% of the measured gain. Give both policies the same clue restrictions, board pairs and unfamiliar partners. Decide how many extra turns a win is worth before evaluation. Record illegal clues, turns and losses. Report the paired difference and interval even if neither wins clearly.
- [ ] **Keep the experiments separate.** Matching 358 of 551 single picks in [C4](../codenames/results/c4.md) tests prediction. All 68 held-out games share a training player. Test unfamiliar people separately. Once the Part B scoring issue is settled, vary which clue comes first and report first exposures separately. More model training can wait until the simple comparison warrants it.

### Hanabi · Could I have known what I threw away?

- [ ] **Start with two identical views.** Give the same hint about twos. Swap the oldest unmarked card with the top draw. A spare yellow 1 can be discarded safely in one deal. Losing the only green 5 caps the other at 24. Check identical observations and both ceilings before and after discarding.
- [ ] **Measure attainable improvement.** Keep the [282 of 287 result](../hanabi/results/humans.md) for two-player games ending at 23 as an all-cards-visible ceiling. Fix one convention and test it with only legal information on matched deals. Report missing action histories, reply cutoffs, automatic discards and scores after losing the third life. Distinguish automatic moves from the player's own decisions.

### Chess ratings · When does a rating settle?

- [ ] **Show who stayed in the sample.** Of 18,285 apparent newcomers, 963 had at least 30 consecutive games and 960 crossed the inferred threshold. The median of 11 belongs to those 960. Vary record length and opponent uncertainty. For the longer records, investigate why 70% were within 100 points of game 61 at game 20 while the model predicted 84%.
- [ ] **Show the price of calibration.** The [one-game study](../chess_ratings/README.md) raised interval coverage from 88.9% to 96.7% while median width rose from 728 to 1,033 points. Compare against a rating prior alone. Report error and width by rating band and clock, resampling games with both players together.

## 3 · Test advice against the rules

### Tenzi, Yahtzee and Peggle · Does the advice win games?

- [ ] **Tenzi.** Four sixes are set aside. Five twos appear. The [deadline proof](../tenzi/README.md) supports switching under its one-face rule. The mean saving is only about 0.054 rolls. Time both strategies within player, vary their order and separate scanning from moving dice. Keep speed advice conditional until elapsed time supports it. Mixed keeps and reacting opponents remain separate questions.
- [ ] **Yahtzee.** With only Chance open and two rerolls left, try 1 1 1 1 6. Keep the six if the bonus is dead, four ones if it is live. Correcting this whole exception gains only 0.114 points per game in the review replay. Prioritize the upper bonus and large straight at the same sheet length. Reconcile [Glenn's policy](../yahtzee/README.md) decision by decision, retaining unexplained differences.
- [ ] **Peggle.** Keep the [stopping lesson](../peggle/README.md). Six wins in ten give about 73% under a uniform prior. With equal players checking after every game, someone clears 95% by game 100 about 53% of the time. Reopen claims about first shot only with recorded duels matched by board and character, varying starter and keeping game order.

### Yu-Gi-Oh!, EV Nova and Pokémon · Can you execute the plan?

- [ ] **Yu-Gi-Oh!** A five-card draw can contain both roles and need the same Normal Summon twice. Preserve the [role calculation](../yugioh/README.md). For one named combo, enumerate legal sequences with a flexible card and a search target in hand, available or banished. Count false successes and misses against a small exhaustive example.
- [ ] **EV Nova and Naev.** Keep EV Nova's 217 credits per ton per jump tied to one landing per visit. In the [Naev comparison](../ev_nova/naev-notes.md), label one commodity per leg and a fresh budget. At 10,000 credits and 50 tons, verify 32 Medicine plus 18 Water against 36 Medicine. Recheck the route bound. Treat reinvesting profits as a separate problem.
- [ ] **Pokémon.** Freeze the challenger selected from [63 teams](../pokemon/results/team-study.md) before generating fresh battles. Hold items and other mechanics fixed while varying voluntary switching. Compare paired results. The challenger won 77.6% in the same table used to pick it.

## 3 · Choose the next research question

### Cannonballs · Two ways to make a square

- [ ] **Start with two piles of 100.** A 4 by 11 base gives layers of 44, 30, 18 and 8. A 5 by 8 base gives 40, 28, 18, 10 and 4. Derive both families by fixing the short side. The [7/12 result](../cannonballs/README.md) counts short sides that allow some length. Fixing the difference between sides changes the problem. Show a gap of two at seven layers as a case the first families miss. Leave the classical square-pile theorem closed.

### Additional comparisons

- [ ] **Boggle.** Randomize which words people learn. Record guesses independently on matched boards and cross out duplicates. Compare unique points per minute with no study. Hold vocabulary advice until the player experiment separates recognition, search time and cancellation.
- [ ] **Maps.** Compare equal-weight and Gaussian neighbors over the same 20 starts. In the review, the equal-weight version won on trustworthiness in zero runs at five neighbors and all 20 at twenty. State that the Pokémon data stayed fixed. For compressed Codenames clues, separate a harmless switch between teammates from a pick that ends the game.
- [ ] **Magic: The Gathering** lives on `github/decks/embeddings` at `e78793b`. Keep it separate from the 18 main studies. If resumed, use its D1 plan and untouched drafts. Compare recovery of color pairs with predicting wins. Include a same-color baseline and avoid using a player's future games to estimate prior skill.

### How to finish each change

1. **Reproduce it.** Record the rules, inputs, code revision and counterexample. Add the smallest regression test, an independent check and the result file behind any new number. Keep historical results labeled when the definition changes.
2. **Publish it consistently.** Follow [the repo instructions](../AGENTS.md) for notebook reruns, shared text, figures and both paper sizes. Update the index where its takeaway changes. Edit open questions in the game README and regenerate [the index of questions](../OPEN.md).
3. **Stop before a new experiment.** For learned or paid runs, merge a plan under [the shared method](../experiments/METHOD.md) first. Specify the baseline, fresh units, effect worth detecting, stopping rule, budget and null result. A larger run earns its place only if the outcome could change a decision.

## Earlier editorial passes

Start with the question someone could ask while playing. Where the short answer changes with the rules, the opponent, or what a player can see, show the case that changes it. Erase has a model for this: a zero can absorb unused cards. A reader who tries that move can follow the later proof.

The first pass brought the symbol count forward in [Spot It](../spot_it/README.md) and put the shelf beside the question in [Maps](../maps/README.md). The [index](../README.md) now distinguishes an observed chess rating from the model and a Codenames test game from a test player. Those changes needed no new experiments.

### Second pass

- [Hanabi](../hanabi/README.md) starts with a score of 23. The count behind the answer comes from the individual human games. A deal's ceiling assumes both hands and the draw pile are visible.
- [Yahtzee](../yahtzee/README.md) puts the eight-rule sheet beside its chance of winning a single game. Its expected score and the per-box breakdown follow.
- [Peggle](../peggle/README.md) opens with six wins in ten and states the prior behind the answer. Checking after every game is a separate question. The README and both paper editions now read the same opening.

### Third pass

- [Mastermind](../mastermind/README.md) plays every possible code once. Compare the total guesses with and without the five-guess guarantee.
- [Egyptian Ratscrew](../egyptian_ratscrew/README.md) gives both players their cards in order. Follow the first sandwich and either slap winner into the same closed set of positions.
- [Peggle](../peggle/README.md) gives the answer to six wins in ten before naming the uniform prior.
