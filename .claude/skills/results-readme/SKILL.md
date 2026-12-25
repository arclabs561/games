---
name: "results-readme"
description: "Use when writing or editing a game README, choosing a worked example, or checking a result quoted in the root index."
---

# Results README

Open with a move, question or result a player can check. If the game supplies a good example, use it. In Spot It, counting the symbol seen six times tells you what the two missing cards share. Keep the rule, opponent or information that makes the answer true.

## Review the opening

1. Identify its reader and purpose. A player needs a choice they can make. A mathematical
   reader may want the obstruction or counterexample. Say which the page delivers.
2. Replay the example with only the stated rules. Explain the tempting choice, the move
   that defeats it and what changes in the reader's understanding. Calling a distribution
   interesting does not explain why its shape matters.
3. Try a nearby case where the conclusion fails. Keep that boundary beside the result.
   A strategy needing unseen cards is an upper bound on play. A smaller expected roll count
   may lose on elapsed time if choosing the next roll takes longer.
4. Check the claimed connection to actual play against the rules, data or a practitioner
   source. Name an artificial opponent, objective or timing assumption. If practical value
   is unknown, explain the mathematical question without inventing advice.
5. Cut repeated praise, section previews and summaries that add no information. Preserve
   useful original examples and qualifications. A study can earn a short entry without
   being turned into a puzzle. Link the derivation where a reader would want to check it.

Try replacing the game with a coin toss. If the whole result survives, ask which
rule or player choice brings the game back. A player who always shoots first in
Peggle faces a different board from the second shooter. If the question still
works better as a puzzle or a statistics lesson, label it that way.

For several studies, preview the relevance review in `docs/review.md`.
Check its objections against an actual deal or rule before changing the opening.

## What goes on the page

- A single result can fit in a sentence with its evidence. Use a table when readers need to compare several results. Say which numbers were proved, checked case by case, computed exactly, observed, simulated or taken from a source.
- Give enough of the rules to replay the example. If two readings change the outcome, show the move where they part.
- Say what the check compared and what agreed. For a simulation, give the sample size, seed and interval. For recorded games, name the dataset and count the games that met the condition.
- Put a command near the question it answers. Link to a longer proof, the experiment plan or the notes in `results/` where the reader needs them. Credit published results and record the sources and licenses of data you use.
- Leave an open question where the evidence runs out. The nine-card deal in Egyptian Ratscrew goes on forever. Whether a full deck can do that is open.

Give each paper-only count a producer and read its output in the paper. For a strategy, state the move order, how ties are resolved and which deals enter the denominator. A policy’s loss rate and the frequency of that policy among people answer different questions.

## Shared with the paper

A block marked `<!-- shared:name -->` comes from `<game>/docs/name.md`. Edit that file.
Run `uv run tools/sync_docs.py <game>` to fill the block with the numbers in `results.json`.
The paper reads the filled README. See `typst-paper-pipeline` to rebuild and inspect print,
phone and HTML editions. Check linked reader excerpts when changing a heading they use.

## Pictures and demonstrations

Draw a board, route or hand when its arrangement explains the result. Put it beside the sentence that uses it and say what to look for. When two totals make the point, write them in a sentence.

- Open the rendered README and inspect each changed picture at phone width. Follow the move
  or inference it depicts. Labels, legal transitions and the information a player can see
  must agree with the explanation. Large source dimensions do not guarantee readable labels.
- **Demonstrate tools with a transcript.** A short code block of a real run beats a screenshot, because it is searchable, readable on a phone and checkable. A test can run the same command and compare.
- **Format:**
  - SVG for drawings and line plots, PNG only for dense plots.
  - About 800 px wide or less.
  - A white background, so the image stays readable in GitHub's dark mode.
  - Alt text that says what the picture shows.
  - Read the chart without the surrounding prose. In Hanabi the solver sees the draw pile.
    Without that detail a reader might count the gap to its score as player mistakes.
- **Reproducible:**
  - Each image is written by a script in the game's folder, with fixed seeds.
  - Matplotlib SVGs set `svg.hashsalt` and drop the date metadata, so the bytes are stable.
  - A test checks that the committed file is what the script writes, or the CI figure check covers it.
- Draw generic boards and cards by default. Before reusing artwork or photographs, verify
  the applicable license or permission and record attribution. Avoid unrelated personal images.

## Length

- If the opening repeats a results table, keep one example and link to the table. Keep the
  assumptions that change the answer with the example.
- Give a long derivation or experiment log its own place in `results/` or the paper. Link to
  the passage that supports the claim.

## Wording

- Numbers in the text match the files the scripts write; a test checks the quoted ones.
- Say "best found" unless optimality is proved, and name who proved it if it is a cited result.
- Report nulls with intervals and the same care as positive results: "no measurable effect (−0.02 to 0.04)", never "did not work".
- Distinguish what was reproduced from what was only read; "the paper reports" versus "recomputed here".
- `readcost check README.md` passes; American spelling; no names except cited authors.

## Completion and scope

Run `docs-check` and `readcost check` on changed READMEs, then review flagged wording for
technical meaning. Recheck the cited counts against their producers and the example against
the actual rules. Stop when a reader can state the question, follow the example and locate
its evidence. Report any check that could not run.

`mathematical-exposition` owns extended arguments. `pytudes-style-analysis` owns notebooks.
`game-solvability-analysis` checks exact claims. `preregistered-experiments` checks empirical
comparisons. `typst-paper-pipeline` covers paper builds and visual inspection.
