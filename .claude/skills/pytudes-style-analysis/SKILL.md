---
name: pytudes-style-analysis
description: "Use when writing or reviewing a game notebook or short analysis program. Check the objective, small cases, saved outputs and figures, then explain what changes for a player or a conjecture."
---

# Pytudes-style analysis

Use when a notebook or short program answers a game question. Read its prose, code, outputs
and figures together. The number of cells or findings does not establish the study's quality.

## Shape of a study

1. **Say the problem in plain words**, link the rules, and show one concrete instance (a board,
   a deal, a target). Then name the harder or more general question the study will reach
   (Boggle, then Inverse Boggle; one Countdown answer, then how many answers).
2. **Introduce the vocabulary where it is needed.** Explain guesses, replies and consistent
   targets before partitioning them. Add a type alias or class only when the program benefits.
3. **Choose the representation and say why.** A Boggle board is a dict from coordinates to
   letters with neighbors precomputed; a Can't Stop roll is the set of pairs it can make, and a
   `Counter` of rolls folds the 24 orderings of four dice into one weighted entry.
4. **Plan in steps, then walk the plan through the concrete instance before the code.** Boggle
   traces the path and prefix for the top-left square; Countdown traces one split of (3, 2, 1).
5. **Write short functions** with a one-line docstring and a return type. Precompute shared
   tables once as named constants (`PREFIXES`). Reuse small helpers (`iterate`, `same`).
6. **Check definitions on cases small enough to do by hand**, with the
   hand enumeration in a comment (`expression_counts((3, 2, 1))[1] == 5`, followed by the five
   expressions). Settle every ambiguous rule with a test that matches how the real game behaves
   (Wordle's reply for NINNY against ANNEX).
7. **Ask, compute, interpret.** Pose a question, show the computation and explain the consequence.
   For a distribution, identify what its shape rules out or changes. Repeated Boggle paths
   can raise the mean count without improving the chance of scoring a word.
8. **Vary a consequential assumption.** Change the opponent, information, scoring or timing
   when it could reverse the conclusion. Keep an open question only if the analysis leads to it.

Before choosing a sample size, estimate the exact search. Seven labeled hand cards have only 127 nonempty subsets. In Erase, combine the possible centers for each subset as a bit set and count their physical weights at the end.

## Method

- **Solve the general problem, then look up the specific one.** Countdown builds a table of
  every value the numbers can make, and the 2016 answer is one lookup; nearby years cost nothing.
- **Brute force first, then a faster method, and check they agree** on every small case before
  trusting the fast one at scale (How to Count Things: enumerate barcodes, then incremental,
  then abstract incremental enumeration, with `same(f, g, range(13))` between each step).
- **Look at a small sample before the full set**: every 100th word, every 250,000th hand. A
  partition of 24 words is readable; a partition of the full list is not.
- **Evaluate every case when it is feasible.** Score a strategy over all targets or rolls.
  Report the summaries needed to answer the question. Retain enough output to check the tail
  or counterexample on which the interpretation depends.
- **Name the metric you optimize.** Check its relation to what the player wants. Expected score,
  chance of beating one opponent and chance of beating nine opponents can favor different
  Yahtzee keeps. A word-frequency model needs human observations before claiming winning advice.
- **Distrust floating point near a target.** Countdown's float count of 2016 expressions was
  wrong; re-checking the near-2016 values with `Fraction` changed the answer. Use `Fraction` for
  probabilities (the Probability notebook's `P` returns one).
- **Define what counts before counting.** Whether `(10+9)+8` and `10+(9+8)` are distinct changes
  the count; state the definition next to the number.
- **Look for counterexamples to reasonable assumptions.** Guessing only consistent words seems
  sensible until nine rhyming words make an inconsistent guess better.
- **Check against outside results**: a published high-scoring board (Boyan's), a sequence lookup
  in OEIS, a published count. Agreement is evidence; disagreement is a finding.
- **Explain surprises** rather than reporting them (24 is not special among targets; in Can't
  Stop every roll makes some even column, which is why even columns top the lists).
- Try `@cache` for a dynamic program. Bound or clear caches when their size becomes material.
- **State confidence.** Say which numbers are checked by simple arithmetic and which would need
  review or an independent implementation.

## Additions for this kind of repository

- Seed every random choice behind a reported number, and print the seed with the result.
- Keep the code a notebook runs importable from a module, so tests can import it instead of
  executing notebook cells.
- Separate exact results from simulated ones, with sample size and interval for the latter.

## Notebook craft

- **Explain why a more elaborate method was needed.** A brute-force search may be too large,
  or an event too rare to estimate precisely by simulation. Zero observed successes still
  permits a probability bound. State what the simpler method established before replacing it.
- **Sanity-check the exact answer against a rough one.** Explain a large discrepancy before
  trusting either calculation.
- **Simulate with uncertainty.** Use an interval appropriate to the sampled unit and its
  dependencies. Multiple words from one board are correlated. A binomial standard error is
  unsuitable for rare events with zero observed successes. Prefer exact values when feasible.
- **Work the algorithm on a tiny case.** Show the probability distribution after one, two
  and three battles, so the reader can check a step by hand.
- **Define it, then understand it.** After computing the optimal strategy, plot it and
  explain its shape. Examples: the Diamond Game's sawtooth with period 12, and Risk's gaps
  and odd–even spikes. Write down what surprised you, then explain it or say it is open.
- **Then vary the setting.** Choose a sweep because it can test an explanation or change a
  decision. Remove plots that repeat the same observation without another useful comparison.
- **Measure the simple human strategy against the optimal one.** The Diamond Game's cutoff
  rule trails the optimum by about 4 diamonds, a gap a player can weigh.
- **Answer the question as it was asked, and then the one you would rather ask,** and say
  how they differ (War: 26 battles in a row, versus winning within 26 plays).
- **Cells are paragraphs.** One step per cell, a sentence above it, and well under a page of
  code (pytudes cells rarely pass 30 lines). Parameters sit at the top.
- **Keep the useful dead ends.** Preserve a failed method when it explains why a tempting
  approach fails. Cut progress reports, repeated conclusions and praise for the analysis.
- **Prediction before the answer.** A "Try it" question, or a guess the reader writes down,
  gives readers a claim to test. Supply everything needed to make the prediction.
- **Pictures of the game itself.** Draw the board, the hand or the deal, not only plots of
  numbers.

## Notebooks that rerun

- Before committing, restart and run all. CI reruns every notebook (nbval) and compares
  figures pixel by pixel, so a stale output fails the build.
- Seeds are fixed in advance and printed. Pytudes sometimes picks "a representative seed";
  this repository never chooses a seed by its result.
- A selected extreme may illustrate a result when its selection rule is stated. Keep it out
  of estimates that assume a random sample.
- **Reading copy.** `just reader` builds the complete reference from saved outputs.
  For a short selection, follow `docs/notebooks.typ` and the `typst-paper-pipeline` skill.
  Keep the question, example, evidence and limit together. Check what remains when you hide
  the code. If Boggle shows a list of coordinates, four rows of letters and the same board
  drawn again, keep the board. Link both notebooks to a shared appendix once.
  Check the rendered pages against the notebook.
  Can you tell which Boggle word owns both ends of its confidence interval? If a row wraps,
  typeset the columns and repeat the headings. Split wide tables into panels that repeat
  the row identifier. Never let a long line of code set the scale for an entire page.

## Inspect the figures

- Open the rendered notebook and its exported reading copy. Inspect every changed figure at
  reading width, including labels, legends, units and captions. Rerunning without errors only
  establishes execution. Fix clipping, microscopic text and unexplained axes before polishing.
- Trace what the marks claim. A nearly straight log-survival curve can hide an oscillating
  chance of ending on the next turn. Plot or calculate that conditional probability before
  calling the process memoryless. Keep a counterexample beside the interpretation it limits.
- Check boards and diagrams against the actual instance. A legal path, turn order or available
  clue must survive the drawing. Use labels as well as color, and explain selected extremes.

## Ownership and stopping

- This skill owns the notebook's computation, saved outputs and sequence of questions.
  `mathematical-exposition` owns proof explanation, audience and mathematical diagram review.
- Use `game-solvability-analysis` for exact solver design and certificates,
  `preregistered-experiments` for learned or paid experiments, `results-readme` for the summary,
  and `typst-paper-pipeline` when the result becomes a paper.
- Finish when the changed claims rerun, a hand case or independent check agrees, the figures
  support their captions, and the prose states the consequence and its limits. Mark an
  unverified claim explicitly. Do not add another technique solely to enlarge the notebook.
