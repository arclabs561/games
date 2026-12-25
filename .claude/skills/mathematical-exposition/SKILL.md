---
name: "mathematical-exposition"
description: "Use when revising game mathematics, proofs, explanations or puzzles. Check what the example teaches, who can use the result, and whether the argument and its pictures agree."
---

# Mathematical exposition

Read the existing passage, its computation and the rules before revising it. Preserve the
author's worked examples and qualifications. A simpler sentence must keep the same claim.

## Principles

1. **Model the reader.** Name the game and give the rules needed for this example. A newcomer
   should be able to try it. An experienced player should recognize the decision and its limits.
   Check actual rules and expert practice before giving strategy advice.
2. **Find the consequence.** Say what the result changes or explains. Tenzi saves rolls, but
   switching can take time. Boggle counts paths, but a word scores only once. If the consequence
   is mathematical, identify the failed conjecture, obstruction or connection. Do not invent
   playing advice to justify a worthwhile theorem.
3. **Let the reader try the move first.** In Erase, a zero can absorb unused cards. Ask the reader
   to use one before they follow the proof that depends on it.
4. **Concrete before abstract.** Work one legal example through to its consequence. A constructed
   example is useful when labeled and checked. Then vary the assumption that makes it work.
   CUP and CAKE each fit the Boggle dice, yet CUPCAKE exhausts their shared supply.
5. **Prepare the reader for a long proof.** Point out what stays fixed or which smaller
   case will settle the next step. A short proof may need only the step itself.
6. **Choose the shortest clear argument.** Try a direct proof when nested contradictions obscure
   the reason. Keep a contradiction when it exposes the obstruction.
7. **Factor long proofs.** State the crucial subgoal, prove it, then finish.
8. **Keep the decisive condition.** Simplify surrounding prose. Keep information available to
   the player, the scoring rule and the quantified cases beside the claim.
   For an optimality claim, compare the theorem’s exact limit with the player’s allowance.
   Try mixing two neighboring choices. In Peggle, playing to a lead of 15 is fastest at
   its own error rate. A 5% allowance leaves room to play some matches to 14.
9. **Test a definition on a case.** Pick an example where the boundary matters. Cut a paraphrase
   that only repeats the definition.
10. **Cut what adds no understanding.** Remove repeated conclusions, praise for the result and
    transitions that announce the next paragraph. Keep the example or explanation they replaced.
    Do not rank studies by length, cell count or the presence of a named theorem.

## Read the argument twice

1. Skip the formulas. At each new definition, identify the question the last example left
   unanswered. Supply the missing question or move the definition to its first use.
2. Read only the numbered figures and tables. Recover the units, denominator, baseline
   and one observation behind each count. A formula compared with another formula can
   yield an agreement rate even when nobody was surveyed.
3. Put the formulas back. Check whether the same example supports the stronger inference
   a reader might draw. An optimal shelf proves a bound attainable. Training a map once
   and obtaining that shelf does not prove the training rule always reaches the bound.
4. Stop when the two readings agree and each assertion has a check. For page turns and
   visual comparisons, use `typst-paper-pipeline`.

## Sentences and symbols

- Separate symbols in different formulas by words ("$8+8-4$ gives 12, $4\times4-8$ gives 8").
- Never start a sentence with a symbol. Never use ∴, ⇒, ∀, ∃ in prose.
- The sentence before a theorem is complete. Theorem statements are
  self-contained: restate hypotheses such as "Let $m \ge 2$".
- "Suppose that", "assume that". Avoid "We have that".
- Use "we" to mean author and reader together. Imperatives ("Replace x by 7") also work.
- One notation per thing, one thing per notation; one word per concept (do not mix "part",
  "collection", "set" for the same idea).
- Define every variable at first use; give its type ("the set S", not "S").
- Display important formulas. Never break an inline formula across lines.
- Spell out small numbers used as adjectives ("seven cards"); digits for numbers as names
  ("the card 7"). Use words for counts and numerals for values ("two or three solutions; the
  solutions are 2 and 3").
- "that" for defining clauses, "which" after a comma. Watch misplaced "only".
- Read a claim with "clearly" covered up. If a step is missing, supply it. Keep the boast in
  Peggle about being "clearly better". The rest of the paper tests that claim.
- Give "this" a clear referent. Name the calculation or argument when several are in scope.
- Keep subject and verb close; put the subject first; shorter sentences; periods over semicolons.
- Avoid noise phrases ("the fact that", "it is clear that", "The reason for X is that").
- Do not echo an unusual word in unrelated places: readers will link them.
- Capitalize Theorem 3, Lemma 2, Figure 1. Ranges with an en dash; minus is not a hyphen.
- Consistent spelling variety (American or British) throughout.
- Humble: no superlatives about your own results. Humor only where the joke needs the math.

## Proofs and claims

- Every claim says how it is known: proved by hand, checked by computer case by case (with
  certificates), or computed or simulated. Label simulated numbers with their sample size and
  interval.
- Let the label show how much a result matters. A theorem is a main answer of the paper, or a
  published theorem known by that name; most papers here have one to three. A proposition is a
  fact worth stating on its own, a lemma is a step toward another result, and a corollary
  follows quickly from one just proved. A two-line proof rarely earns "Theorem". Give a result
  the same label in the README, the notes and the paper.
- Keep a dependency map of the results, and keep it accurate when proofs change.
- When a proof rests on a computer check, say so in the proof title ("Proof, using Theorem 15")
  and name the finite premise at the step that uses it.
- Use a defined term only in its defined sense. If "group" means a legal move, write "set of cards"
  for anything else; a statement about "no group" is weaker than one about "no set of cards".
- When a proof uses a fact twice, state it once where its objects are defined (for example "two
  or more nonzero cards are never in both families") and cite it.
- Gloss a technical term without changing its definition. Explain "affine" as having the form
  Ax + B. An NP-completeness claim needs its decision problem and reduction, beyond a statement
  that the search is large. Explain how a bound is derived where it is used.
- Every symbol in a proof is in the glossary (∪, ⊆, |v|), or replaced by words (⊎ became
  "together").
- When a worked example has a table, add the column that says why each row works; "checking takes
  a moment per row" leaves the reader to do it.
- Match claims to the sources' words: the rules do not name operations, so write "the likely
  intent" and "a more generous reading", and quote the authors when describing their aims.
- Prefer "most of the work" to "all the work" when a count says 1,144 of 1,165.
- Introduce the standard mathematical name beside the plain-language
  explanation when it lets readers follow the literature.
- Define notation before the result that uses it: a displayed sentence ("For two numbers x and y,
  write S(x, y) = ...") ahead of the lemma, a new word ("tame") ahead of the proposition, a
  convention ("let x = 0 if there is none") as its own sentence. Never inside a hypothesis or
  mid-proof.
- A theorem makes one claim per sentence. "A is B if and only if C. This happens exactly when"
  hides which claim "this" is; write "A deal is dead exactly when one of the following holds".
- Put a corollary next to the theorem it follows from, not in a later section of variations.
- Trace computed numbers to retained outputs and cited numbers to their sources. Check a
  changed numerical claim independently where practical, including its denominator and rounding.
- "All 20,000 sampled deals" is fragile: a larger sample found six exceptions. Write "all but k
  of N" and give N.

## Computation in the text

- Ask, compute, interpret: a question in one sentence, the computation that answers it, then
  what the result means. A number with no question before it reads as decoration.
- Explain a new concept where it first matters. Add notation or a code abstraction only when
  later work uses it.
- Trace one small case by hand before the general argument or program (one split of three
  cards, one path on the board), so the reader has watched the machinery work once.
- Define what counts before giving a count: whether two bracketings, or two orderings of the
  same cards, are "different" changes the number.
- When two methods agree, say on which cases they were compared. Say so too when a number rests
  on one implementation.
- Keep a variation when it tests an assumption or opens a specific unresolved question.

## Writing for a parent and a young child too

Use these ideas for a paper meant to be read with a child. Choose the aids the reader needs. Keep the formal mathematics.

- **Reading guide** on page 1: which sections tell the story with arithmetic only, which prove
  things, and where the reader can stop with a complete result.
- **Idea boxes**, two to four sentences each, at the first use of a tool: what a proof is,
  remainders as a clock (read ≡ aloud as "leaves the same remainder as"), multisets as bags of
  cards, "n choose k", induction as a property climbing a tree, "if and only if", certificates,
  what a solver like z3 does.
- **Try-it puzzles** before the answer, with enough rules and data to solve them on the page.
  A prompt that requires an unseen search is a worked example. Label it accordingly.
- **Draw a picture when it makes an inference visible.** Place it beside the words about it.
  Draw the real cards first, then the letters.
- **Glossary** of words and symbols with how to read each aloud.
- **A sense of scale** for big numbers ("one minute per hand, about twenty weeks").
- Say symbols in words the first time so the passage can be read aloud.
- **Order for two audiences:** story first (the game, the answer, one worked proof, advice for
  the table, puzzles), then the proofs, then how everything was checked. The lay reader's payoff
  must not sit behind fifteen pages of proofs. Keep verification in one section that opens with
  a table of how each claim is known and the dependency map.
- **Epigraphs.** Keep one when its joke needs the section's mathematics. Verify the quotation.
  Never invent dialogue, childhood memories or an author's reaction to make prose feel human.
- **Margin notes:** use a child's question when it adds a way to try the idea. Omit a note that repeats the paragraph.
- In a section that is all puzzles, set them as plain numbered items; boxes are for interruptions
  in running text.
- An Idea box belongs at the first use of its word. If the word must appear earlier (in the
  introduction or the plan), gloss it there in a clause.

## Diagrams

- Read the picture as an argument. Trace each arrow, state, player and time step against the
  rules. A Tenzi chain showing only adjacent counts suggests that a roll gains at most one
  match. Show all outcomes for one state when the full graph would be crowded.
- Check what each player can see. A Hanabi diagram must identify who draws the last card and
  who has a turn left to give the clue. A solver's knowledge cannot label a player's decision.
- Captions name the inference and any selection rule. Identify an extreme sampled board as an
  extreme. Removing decorative marks must leave the argument intact.
- Keep color meanings consistent and duplicate distinctions in labels or line styles. Use the
  existing restrained palette. Mathematical correctness must survive grayscale.
- Inspect the rendered figure at its intended reading width. Enlarge or rearrange labels that
  require zooming. A smaller drawing is useful only while its evidence remains readable.

## Exercises, notation and proof structure

**Exercises and puzzles**
- State prerequisites when they affect who can attempt the problem. Give a hint and an answer,
  or mark an open problem and give the known partial result. Avoid untested difficulty ratings.
- Credit the source of each puzzle, the way chess problems name their composers. Say "folklore"
  only when that attribution is supported. Otherwise say the source is unknown.

**Notation**
- Choose notation that makes the identities hold for every integer, with no exceptional cases.
  Then a formula can be used in the middle of any calculation without stopping to check its
  edge cases.
- Iverson's bracket [P] is 1 when P is true and 0 otherwise. It turns case analysis into
  algebra, and it lets a sum run over all k with the condition inside: write the sum of f(k)[P(k)]
  over all k. Treat a false bracket as a strong zero that cancels even an undefined factor, and
  say so once.
- Prefer mnemonic notation, such as braces for set partitions.
- Introduce notation when it reduces repetition. Reserve distinctive names for central ideas.
  Repeat the type with the symbol ("the deck D") so a reader who forgot can carry on.
- Match the literature's notation. When citing a result written in other notation, restate it in
  ours.

**Proofs that cannot hide a gap**
- Write long proofs, and every proof that rests on a computer check, as numbered steps, each
  with its own short proof.
- Go one level deeper wherever a curious reader would ask "why?". The last step of every proof
  and subproof restates the goal ("Q.E.D."), so a proof cannot end on a statement that is not
  what was to be shown.
- A step may cite only earlier steps at its own level or above, and the hypotheses in scope.
- Use this structure to check certificates even when the printed proof is prose.

**Structure**
- The introduction states the results accurately. It gives a special case before the general
  theorem, says what is new against earlier work, and shows sharpness with a counterexample when
  one exists.
- Each section should be summarizable in one result the reader may keep and forget the rest.
- Don't overcompress. A text shortened by removing examples, motivation and English is harder
  to read, not easier.
- Write a rough complete draft first, then revise. Write for your past self, who knew the
  background but not this result.
- Put historical context where it establishes attribution or explains the question's origin.

## Ownership and stopping

- This skill owns the argument, its explanation and the mathematical meaning of its pictures.
  `pytudes-style-analysis` owns executable notebook structure and outputs.
- `game-solvability-analysis` owns solver correctness and certificates. `results-readme` owns
  the README's selection and arrangement of results. `typst-paper-pipeline` owns paper builds
  and page-by-page visual checks.
- `preregistered-experiments` owns empirical claims about players and models, including the
  sampling and uncertainty that limit advice based on those experiments.
- Stop when a reader can replay the example, identify why the conclusion follows and see where
  it stops. Resolve factual and visual defects before further polishing. Preserve uncertainty
  about reader appeal unless real readers were tested.

## Review checklist (run before every version)

    grep -n -i -w 'obviously\|clearly\|trivially\|easily\|just' body.typ
    grep -n -o -i 'colour\|practis\|licence\|neighbour\|analys[e]d\|centre' body.typ   # if American
    grep -n -o '\. \$' body.typ            # sentences starting with a symbol
    grep -n -i '<names of private people>' body.typ

- Read each theorem alone. Then check every shorter version of it against the hardest exception.
  In Erase the hand 1 6 6 7 7 7 7 defeats a claim about using all seven cards, even though six suffice.
- Read the text with the formulas replaced by "blah": does it still flow?
- Does every term on a figure or axis appear defined in the text?
- Does each Idea box sit where the idea is first used, and each puzzle before its answer?
- Is any page carrying more than two boxes?
- Does every definition match the code that produced the numbers attached to it?
- Does every "the authors say" match a quotation from the source?
- Can readers tell what was counted and why the answer matters?
- Hard-coded cross-references: `grep -n -o 'Section [0-9]\+' body.typ` should find nothing; use
  labels, so that reordering sections cannot leave stale numbers.
- Bare openers: `grep -o '\(^\|[.:] \)\(That\|This\) \(is\|happens\|gives\|proves\)' body.typ`.
  Give each a noun.
- Numbers lost or gained since the last version:
  `pdftotext old.pdf - | grep -o '[0-9][0-9,.]*[0-9]%\?' | sort -u` against the same for the new
  file, with `comm`. Every difference should be one you intended.
- Run readcost on the prose (HTML export with formulas, tables and code stripped). Treat noun
  stacks and long dependencies as real; flags next to stripped formulas are usually false.
  Also count colons per 1,000 words and rewrite colon-before-a-reveal sentences.
- Check outside facts (counts for related games, quotations from rules sheets) against their
  sources again before release, and recompute the ones a short script can reach.
