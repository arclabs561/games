# Games research and editorial plan

**Implementation record · December 2026 · Original review at `3859ae2`**

All 18 studies on `main`, including the seven notebooks. Checked items have evidence in the repository. Open items name the remaining work, including questions that need original records, new players or a fresh comparison.

**First, a correction in Egyptian Ratscrew.** Survival can halve every six cards even though two of the next six cards have no chance to end the game. The [exact calculation](../egyptian_ratscrew/README.md) and [notebook](../egyptian_ratscrew/egyptian_ratscrew.ipynb) now distinguish a geometric rate, a pooled rate and a next-card probability.

### Order of work

| Pass | Work | Ready to move on when |
|---|---|---|
| Cut · Before expanding | Remove obsolete cases and checks. Separate exploratory files from evidence. | The named readers still work in a clean checkout and a deliberately wrong result fails. |
| 1 · Correct | Ratscrew, Codenames, Boggle, FreeCell and Pokémon | A test catches each misleading claim, or the missing evidence and the limit it imposes are explicit. |
| 2 · Explain | Boggle, Pokémon, Erase, Maps and the puzzles | A reader can try one example, predict a result and check the reason by hand. |
| 3 · Measure | Partners, ratings, dice, decks and trading | The comparison names the decision, the alternative and the observation that would change the advice. |

**What changed the advice?** The [Codenames calculation](../codenames/results/single-peak.md) gives a case where asking for two words is worse than one and three beats both. In [Yahtzee](../yahtzee/README.md), fixing the last turn can earn 4.57 points when it applies and only 0.114 per game. Keep the Codenames pilot comparison open until the original replies are available.

### What earns a place

Keep the player's question and the smallest example that makes a plausible answer fail. Then give the explanation a skeptic can check. Name the rule, information or sampling choice that changes the answer. End with what the player should do differently, or say why the evidence gives no advice yet.

The [open questions](../OPEN.md) remain the research inventory. Keep historical results when they provide a comparison. Keep the evidence needed to challenge a result. A checked item records the stated result or correction, with the limits beside it.

## Cut · What should leave the repository?

**Delete obsolete material. Untrack useful local output when the project can do without a shared copy.** Six files were retired. The ten Codenames case pages that readers still need remain in the repository.

### Obsolete material

- [x] **The eleventh Codenames case.** Removed `c10-041.md`. Rescoring in `18fabd6` replaced board 41 with 243. The [test](../tests/test_codenames_diagnose.py) now requires exactly the first ten case files selected by [the ranking](../codenames/results/diagnostics/disagree.json). An extra page fails too.
- [x] **The local ROM narrative.** Remove “ROM identity review” and the remaining local-file assumptions in [the Emerald Kaizo notes](../pokemon/emerald_kaizo/lab_notes.md). Commit `2fc19fc` withdrew the local fingerprint. Keep the probability model, documented inputs and specific unknowns about encounters. A reader should be able to tell which data the calculations actually use.

### Replace the check, then remove the old files

- [x] **Spot It.** Replaced the [number check](../tests/test_spot_it_readme.py) and removed its old list. Changing “on the 55 cards” to “on the 57 cards” used to pass because both numbers occur elsewhere. The test now derives the deck and deletion counts, rejects the wrong box size and accepts a new citation number.
- [x] **Hanabi, Pokémon and Yahtzee.** Replaced the other three frozen lists with checks of actual deal counts, minimum covers, repeated faces and reachable bonus totals. The [Yahtzee test](../tests/test_yahtzee_target.py) still checks the reported numbers. Removed the unused helper. Unrelated numbers no longer determine whether these checks pass.

**How to check a cut.** Search the current tree for direct references, filename patterns, imports and published links. Read the commit that introduced it. In a disposable checkout, leave out the candidate and run its readers, generators and tests. Delete a stale file. Untrack a useful local product with a narrow ignore rule. If the result cannot be reconstructed, keep its record.

## Cut · Which outputs deserve a shared copy?

### Untrack selectively

- [x] **Keep local Codenames runs out of Git.** Dropped `--out` from the [RL example](../codenames/results/README.md). A test exercises the CLI with training replaced by a fixture and checks that it prints JSON and leaves the files alone. The historical potion and Qwen results still support the gains of 0.17 and 0.30 quoted in [C3](../codenames/results/c3.md).
- [ ] **Untrack routine C10 case pages once readers can regenerate them.** Keep two contrasting examples, boards 209 and 230, with opposite signs of disagreement. Make the other eight available through `uv run python -m codenames.diagnose case C10 <board>` alongside [the table](../codenames/results/diagnostics/disagree.md). First reproduce all ten from a clean checkout. Replace the eight links, change the generator's default output and test the retained set and the commands. Until the data and model dependencies work, keep all ten current pages. Never ignore the directory containing the two published cases.

### Cut maintenance even when the files are small

- [x] **Codenames summaries.** Retired the duplicate “Short answers” section. The [experiment index](../codenames/results/README.md) points to each study. The [crossplay note](../codenames/results/crossplay.md) gives both ranges of win rates, the board count and the limits on interpreting them.
- [x] **Tenzi demonstrations.** Cut the unrelated weighted-die Gumbel example from [the simulation](../tenzi/monte_carlo.py) unless it answers a Tenzi question. Preserve the fixed-face simulator that [the test](../tests/test_tenzi.py) calls. Update the README and run both the fast example and the strategy test.
- [x] **FreeCell graphic.** The [new chart](../freecell/results/least-cells.svg) reconciles the survey and the follow-ups. It includes all 32,000 deals and keeps the four undecided deals visible. Tests verify the counts.

### Keep deliberately

At the original review, 797 tracked paths totaled about 38.5 MB before compression. Two pairs matched byte for byte. Two empty files mark Python packages. Two Z3 scripts each need a lockfile. All eight PDFs are linked publications with rebuild checks.

Keep the Boggle dictionaries for comparison and independent solvers for verification. Maps reads the older Pokémon CSV. Yahtzee's `cards.py` reads the search logs. Keep Hanabi's run records and notebook figures. A machine's global ignore file also matches the six shared skills. The project deliberately tracks them.

## 1 · Correct the claims

### Egyptian Ratscrew · Can the game end on the next card?

- [x] **Give the exact counterexample.** Deal two 2s, two 3s, a jack and a queen uniformly to two players. Flip a fair coin for each slap. Use the [game's stopping rule](../egyptian_ratscrew/termination.py). After 19 cards, the chance of still playing is 19/1,440. Six cards later it is 19/2,880.
- [x] **Prove the pattern repeats.** Propagate exact fractions over the 1,528 reachable positions. For each unfinished position, its probability after card 25 is half its probability after card 19. Check all entries, including zeros. The transition rule is linear. Applying it to half the probability gives half the next probability, so the pattern repeats.

| Next card | 20 | 21 | 22 | 23 | 24 | 25 |
|---|---|---|---|---|---|---|
| Chance of ending, given play continues to that card | 4/19 | 0 | 0 | 1/5 | 1/8 | 2/21 |

- [x] **Fix the interpretation.** In the [notebook](../egyptian_ratscrew/egyptian_ratscrew.ipynb), replace the claimed one-card limit with the six-card cycle. Plot the six phases beside the smooth trend. The sixth root of one half, about 0.891, describes survival averaged geometrically over a cycle. Theorem 1 gives an upper bound. Keep the apparent steady rate for 52 cards labeled as simulation.
- [x] **Check the estimator too.** The pooled rate counts endings divided by all subsequent cards played. After card 20 its exact target here is 15/154. Divide survival at 20 by twice the sum of survival at 20 through 25. Compare the simulation with that target. Correct “under 0.003” in the challenge section. The king and ace rows report 0.0035.

### Codenames · What if the guesser stopped?

- [x] **Protect the Part B comparison.** For “trooper, 2,” try SOLDIER and stop. Appending ROOM, the assassin, turns +1 into −8. The [regression](../tests/test_codenames_human_pilot.py) checks both. The human summary withholds the affected model comparison. The corrected [main C11 replay](../codenames/results/c11.md) and human scores stay separate.
- [x] **Qualify the benchmark.** The [bounds](../codenames/c11_bounds.py) check 80 items per model. The pooled difference ranges from −0.3875 to +0.025 under the short-reply model. Its sign is unresolved. These are missing-information bounds, without a confidence level. If the original replies surface, score only named words and rebuild the 40 paired differences and intervals.

## 1 · Bring the notebooks up to date

### Boggle · Which questions are still open?

- [x] **Reconcile the ending.** The [notebook](../boggle/boggle.ipynb) asks if any 5 by 5 board can beat 10,112. The [results](../boggle/README.md) already give 10,397. Rescore both boards with `enable1.txt`, the three-letter minimum and the same scoring. Preserve the proof that no single change helps the first board. Leave global optimality open.
- [x] **Separate what the sample suggests from what is proved.** Link the [exact counts](../boggle/word_probability.py) for three faces and shorter Qu cases, including TOE at 19.0966%. Longer words still have bounds. Explain why a guarantee for one word does not rank a list selected afterward. A simultaneous bound over the whole fixed dictionary can cover that selection.
- [x] **Preserve the old question.** The 2016 notebook (`8407a72`) asked which words opponents might miss and whether the best boards have 40% vowels, as a friend suggested. The old graph divided each group's total by all boards. Compare means within each vowel count, as the 2026 rewrite does. The intervals for six and seven vowels overlap. Avoid crowning a winner. Date Hall's theorem to `e794d2a`, November 2026.

### Pokémon · Can gaining a choice hurt?

- [x] **Test the meaning of coverage.** In [the scoring code](../pokemon/scoring.py), Ground scores 6. Adding Normal drops it to 2, even though it now hits Flying and can still use Ground against Rock. Preserve the historical score as an illustration. For a player free to choose, use the best available multiplier against each defender. Test that adding an option never lowers any of those values.
- [x] **Show how fragile “best defense” is.** One hit of each type costs Steel/Fairy 13.25 and Steel/Flying 13.5 in total damage multipliers. One more Ground hit makes those 15.25 and 13.5. Publish both rows. Test measured attack frequencies before recommending a typing.

### FreeCell · Count what both solvers checked

- [x] **Reconcile the [survey](../freecell/report.py).** Matched all 32,000 minima to three archived computation runs. Of 64,457 losses, both solvers recorded 64,386. On [all other 71](../freecell/results/loss-coverage.json) A returned unknown and B proved a loss. The split was 2, 49 and 20 with zero, one and two cells. There was no contradictory verdict.

## 2 · Give the reader a proof

### Boggle · Why can you spell CUP and CAKE but never CUPCAKE?

- [x] **Add the harder example after FAKE and JAZZ.** On New Boggle cubes, only three dice show any of C, P or K. One can supply C, another C or P, the third P or K. Every three of the four required positions C, C, P, K fit. All four cannot. Check the four deletions and the full word on the new cubes. Build a board for the full word on the classic set.
- [x] **Explain why Hall's test suffices.** From a stranded letter, visit its possible cubes, their current owners and their alternatives. A free cube lets you move assignments back along the chain. Otherwise the visited letters outnumber the visited cubes by one. Once assigned, lay the cubes along a winding path. This answers whether *some* shake works. A particular board still needs adjacent letters.
- [x] **Turn anagrams into a prediction.** Reversal preserves every path. Rearranging TEA, ATE and EAT preserves the expected path count under fair placement, yet their board probabilities are about 17.67%, 17.25% and 16.71%. Derive the common expectation from 408 directed paths. Show a board with repeated paths and score each word once. Verify all three rates against the exact counter.
- [x] **Give “unseen” two meanings.** The [held-out comparison](../boggle/results/unseen.json) freezes vocabulary at 100 and 500 boards for three seeds and scores another 100 boards per seed and cutoff. At 500, Good–Turing predicts 11.5–11.8 new words per fresh board, close to 10.8–12.4 observed. Chao2 yields 8,057–8,560 missing words against 148,333–148,649 actually missing. A lower bound this far below the count tells us little about the size of the vocabulary.

### Pokémon · Why seven attack types?

- [x] **Show the lower bound before the search.** Take Normal, Electric, Water, Psychic, Bug, Dragon and Fairy as single-type defenders. On the Generation 6 chart, their weakness lists are pairwise disjoint. No attack covers two of these defenders. Even if the other eleven vanished, six attacks would still fall short.
- [x] **Match the bound.** Dark, Electric, Fighting, Flying, Ground, Ice and Poison cover all 18. Print the seven weakness lists, check that none overlap, then verify this cover and recover all ten minimum covers in the [notebook](../pokemon/pokemon.ipynb). Removing one member of a particular cover alone cannot exclude a different six.

## 2 · Show when the answer changes

### Erase · Should I take the obvious pair?

- [x] **Lead the classroom explanation with the nine.** Hold 1, 2, 3, 4, 7, 8, 9. The center shows 6, 7, 8, 9. Spending the 1 on the center 9 strands the 9 in hand. Take the three hand pairs first and use the center 6 for the 4. Under the [printed rules](../erase/docs/rules.md), prove this always minimizes leftovers by treating each complementary pair separately. Include two fives and the reusable center.
- [x] **Change one rule at a time.** Keep the hand and put four fives in the center. Pairs alone leave the 4. With addition, subtraction and multiplication, use `(1+9) + ((2+8) − (3+7)) × 4`. All seven cards disappear. Explain why that zero works for any spare. Put 96.02% stuck under printed rules beside one in 204,722 under the extension.
- [x] **Measure what wins.** Reproduce the review's two-player, five-round calculation with fresh deals and a shared center. Hand pairs first wins about 69.4% against taking all center matches first. Count ties separately. Check small hands by exhaustive play and the weighted totals by simulation. These are artificial opponents.
- [x] **Audit the proposed proof.** The [classroom note](../erase/classroom.md) checks the two modular families and explains why `1 6 6 7 7 7 7` works only with a subset. The [second construction](../erase/hand_constructions.py) checks the witnesses with [verify_certs](../erase/verify_certs.py). The finite tables remain part of the evidence. The longer exposition still needs a separate review before claiming a short proof.

### Maps · Which shelf would you keep?

- [x] **Prove the best worst jump.** For the 139 CSS colors in Oklab, black needs a neighbor. Its nearest is midnight blue, about 0.322 away. The [self-organizing map's order](../maps/results/maps.json) attains that bound. Verify every color appears once, then compare the largest step with black's nearest distance before rounding. The least-total order puts black first and midnight blue 135th. Its worst step is 0.407.
- [x] **Make the four notebooks answer different questions.** In [shelf](../maps/shelf.ipynb), compare total and worst jump. In [JL](../maps/jl.ipynb), compare distortion with changed clue picks. In [SNE](../maps/sne.ipynb), show why preserving one close neighbor can lose the wider group. In [SOM](../maps/som.ipynb), report how tied positions change the rankings. Repeat on the same data and seeds, and say which decision each measure supports.

## 2 · Make the puzzle explain itself

### Drive Ya Nuts · Was the designer lucky?

- [x] **Ask how the box was filled.** Reproduce three chances of uniqueness from [the same table](../drive_ya_nuts/exact_counts.csv). Draw seven distinct pieces uniformly and get 5.35%. Draw a solvable set uniformly and get 78.6%. Draw a completed arrangement uniformly and get 60.9%. A puzzle with ten solutions gets ten tickets in the last draw. Show the denominators and count rotations consistently.
- [x] **Keep the original seven-hexagon sketch.** Trace the 2016 question to today's enumeration. Present a representative of the 360 sets with 20 solutions. Check the renaming and center counts, then explain by hand why the consecutive piece stays outside in that representative. Credit [Taylor's enumeration](https://gist.github.com/pjt33/54c97c5fca7e872cfb2dcd003f9b1728) allowing repeats. Leave human difficulty and manufacturing practice open.

### Egyptian Ratscrew · Can either slap winner escape?

- [x] **Prove the nine-card deal.** The [worked proof](../egyptian_ratscrew/nine-cards.md) reduces two layouts to one by pausing after the sandwich goes down. Both winners return to that decision, after 35 or 57 cards. Replay both leaders and both winners. Awarding every slap to the short hand or every slap to the long hand gives each player half the slaps at different speeds. Allow runs of four and the deal can end on card 14. The full-deck problem remains open.

### FreeCell, Mastermind and Spot It · What would count as progress?

- [x] **FreeCell.** In [27708](../freecell/README.md) with one cell every card can move. The four of clubs and six of spades can each reach home, but no recorded layer contains both. The 51 layers account for all 277,578,773 positions counted by both solvers. On 11982 the two red aces give an even smaller obstruction. A direct explanation from the deal would improve these computational proofs.
- [x] **Mastermind.** After 1123, 1415 and 1256 each return one exact and one misplaced, six secrets survive. Show that the impossible guess 1161 separates all six while no survivor does. Replay [both trees](../mastermind/results/optimal.json) on all 1,296 secrets and show how 27 changed outcomes net one extra guess. The [M1 simulation](../mastermind/README.md#does-the-word-list-change-the-answer) gains 1.09 percentage points with common words. Reserve claims about Fallout for recorded screens.
- [x] **Spot It.** Keep [the reconstruction](../spot_it/README.md) and its credit. The [draw calculation](../spot_it/results/chances.md) now shows why all unlabeled hand patterns survive two deletions. Of 102,900 triplet-free sevens in the model box, 4,116 cannot extend. Drawing at random still gives 1/50 in either deck. A named edition needs an actual card list and a check of every pair.

## 3 · Test advice against what players know

### Codenames · Would the clue actually help my partner?

- [ ] **Compare against asking for one word.** On C3 boards that rule captured about 97% of the gain. [C13](../codenames/results/archived-followups.md) used padded replies on 375 boards. Recover original answers before scoring it again. For whole games match legal clues, boards and unfamiliar partners. Fix the value of a turn, then report paired wins, turns, illegal clues and intervals.
- [ ] **Keep the experiments separate.** All 68 [C4](../codenames/results/c4.md) test games share a training player. [C15](../codenames/results/archived-followups.md) changed distractors on training turns and helped the language model more than its control. Neither tests unfamiliar people. After correcting Part B, vary clue order and report first exposures separately.

### Hanabi · Could I have known what I threw away?

- [x] **Start with two identical views.** Give the same hint about twos. Swap the oldest unmarked card with the top draw. A spare yellow 1 can be discarded safely in one deal. Losing the only green 5 caps the other at 24. Check identical observations and both ceilings before and after discarding.
- [x] **Measure attainable improvement.** In [68 of the 287 games at 23](../hanabi/results/matched.md), people scored 25 elsewhere on the same cards. Replayed all 3,079 records, fixed the decoder and varied the literal clue. Mean gains per distinct order were 1.05 and 0.61 with two and three players. Counting games or orders reverses the human comparison. H5 records two cutoffs, seven automatic moves and five losses on strikes. All strikes came from chosen moves.

### Chess ratings · When does a rating settle?

- [ ] **Show who stayed in the sample.** Of 18,285 apparent newcomers, 963 had 30 consecutive games. The median of 11 belongs to the 960 who crossed the inferred threshold. [Changing opponent uncertainty](../chess_ratings/README.md) can reverse a verdict. Recover the original rows to vary record length and explain 70% versus 84% at game 20. Both comparisons already use a noisy game 61.
- [ ] **Show the price of calibration.** Coverage rose from 88.9% to 96.7% as median width rose from 728 to 1,033. [Prior widths](../chess_ratings/results/sensitivity.json) and the paired evaluator are ready. Measure error by clock and rating on the original rows. Separately, settle [R1’s threshold](../chess_ratings/README.md#does-a-puzzle-have-a-single-difficulty) before scoring puzzles. The curve crosses half repeatedly in 1,291 validation puzzles.

## 3 · Test advice against the rules

### Tenzi, Yahtzee and Peggle · Does the advice win games?

- [ ] **Tenzi.** Four sixes are set aside. Five twos appear. The [deadline proof](../tenzi/README.md) supports switching under its one-face rule. The mean saving is only about 0.054 rolls. Time both strategies within player, vary their order and separate scanning from moving dice. Keep speed advice conditional until elapsed time supports it. Mixed keeps and reacting opponents remain separate questions.
- [ ] **Yahtzee.** With only Chance open, keeping four ones when the bonus is live adds [0.114 per game](../yahtzee/results/chance-replay.json) for the exception rule. At eight rules a larger upper multiplier lost 2.006 and chasing straights sooner lost 10.249. [Three readings of Glenn](../yahtzee/results/card-search.md) miss his 218.18. Compare individual decisions with an original implementation if one surfaces.
- [x] **Peggle.** Keep the [stopping lesson](../peggle/README.md). Six wins in ten give about 73% under a uniform prior. With equal players checking after every game, someone clears 95% by game 100 about 53% of the time. Reopen claims about first shot only with recorded duels matched by board and character, varying starter and keeping game order.

### Yu-Gi-Oh!, EV Nova and Pokémon · Can you execute the plan?

- [x] **Yu-Gi-Oh!** In the [Rescue Rabbit example](../yugioh/README.md#when-can-drawing-two-cards-hurt), drawing a Warwolf can ruin the play even if the banish hits nothing useful. The two-role count misses working hands and accepts impossible ones. The [calculation](../yugioh/results/rabbit.md) includes both roles for Goblindbergh and distinguishes drawn, banished and available targets. The test lists all 3,780 small-deck outcomes independently.
- [x] **EV Nova and Naev.** EV Nova's 217 credits per ton per jump assumes one landing per visit. The [Naev comparison](../ev_nova/naev-notes.md) now checks mixed loads against a single commodity per leg, with a fresh budget. At 10,000 credits and 50 tons, compare 32 Medicine plus 18 Water with 36 Medicine. The route certificates cover all three budgets. Reinvestment remains a separate problem.
- [ ] **Pokémon.** The 77.6% challenger won 75.2% and 70.6% on [archived battles](../pokemon/results/p2.md) without and with voluntary switching. The difference remains uncertain. The five flagged damage checks cannot affect either comparison directly. Investigate their cause and use fresh paired seeds for a prospective test with the same teams and mechanics.

## 3 · Choose the next research question

### Cannonballs · Two ways to make a square

- [x] **Start with two piles of 100.** A 4 by 11 base gives layers of 44, 30, 18 and 8. A 5 by 8 base gives 40, 28, 18, 10 and 4. Derive both families by fixing the short side. The [7/12 result](../cannonballs/README.md) counts short sides that allow some length. Fixing the difference between sides changes the problem. Show a gap of two at seven layers as a case the first families miss. Leave the classical square-pile theorem closed.

### Additional comparisons

- [ ] **Boggle.** Randomize which words people learn. Record guesses independently on matched boards and cross out duplicates. Compare unique points per minute with no study. Hold vocabulary advice until the player experiment separates recognition, search time and cancellation.
- [x] **Maps.** Compare equal-weight and Gaussian neighbors over the same 20 starts. In the review, the equal-weight version won on trustworthiness in zero runs at five neighbors and all 20 at twenty. State that the Pokémon data stayed fixed. For compressed Codenames clues, separate a harmless switch between teammates from a pick that ends the game.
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
