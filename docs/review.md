# When should we stop editing?

In Hanabi the prose said to hint “five” while the diagram said “blue.”
Both are legal moves. Only one describes the strategy in the text.
That gives us a useful test of a revision. Can a new player tell which
hint to give and who draws the last card?

## Would a player ask this?

Before polishing the pages, try changing the rule that matters most.
In Yahtzee a player may know the score to beat. Would we still keep
the same dice if that score went up by one?

```sh
just review-relevance yahtzee hanabi --out .state/questions
just review-relevance yahtzee hanabi --out .state/questions --live
```

The first command writes local prompts. Inspect them before the second
command sends text to the selected Pydantic AI provider. Omit the game names
for the whole index. Add `--chapters DIR` to both commands to review numbered
Typst chapters (`c01.typ`, etc.) alongside the index, worked questions and
study excerpts. The reviewer reads source text only. It cannot see a figure
or check a move against an external rulebook.

Read `summary.md` for proposed changes and `report.json` for omissions,
usage and failures. Quotes must match the supplied text. Check the inference
yourself. Repeating a live run in the same directory reuses valid judgments
for unchanged inputs. The review never edits a chapter or votes to retain it.

## Sample diagnostics

Can a new reader trace CUP on the first board? These commands sample the
same four Boggle pages. Run them from the checkout. They need Python 3.12+,
uv, just and Poppler. Run `just book` first to build the PDFs.

```sh
just review-samples book/Games-Phone.pdf --pages 3-6 --samples 4 --jobs 3 \
  --out .state/boggle-samples
just review-samples book/Games-Phone.pdf --pages 3-6 --samples 4 --jobs 3 \
  --out .state/boggle-samples --live
```

The first command writes a local `plan.json` with the page selection and
an upper bound on calls. Only `--live` sends the selected page images,
extracted text, skill guidance and reader goal to the provider. The default
uses `openai-codex:gpt-6-luna` for readings and `openai-codex:gpt-6.3-astra`
for checking through Pydantic AI. An explicit `--model` sets both; use
`--check-model` to override just the checker. You can select a native OpenRouter model
with `--model openrouter:VENDOR/MODEL`. The CLI adapter cannot place a
variable request after the images, so this command uses the native adapters.

The first reading of a batch gives the provider a chance to cache the
prefix. The remaining reads run in parallel, up to `--jobs` at once.
Readings of the same view share instructions, text and images. The final
reading ID, perspective and optional hint follow the shared prefix. No reader sees another answer. Codex gets a stable cache key.
OpenRouter gets a cache breakpoint on routes that support one. Look for
`cache_read_tokens` in each reading’s usage to see what the provider reused.

Each reading can list up to `--limit` problems (default eight) or none. Every
reading also records a short observation with physical page references, answering
the focus even when it reports no problem. Hinted readings explicitly answer
the hypothesis there. These observations appear in `summary.md`; they remain
model claims to check against the pages. The required observation changes the
response schema, so older cached readings will be sampled again.
When a batch has findings, one more call checks them against the pages.
The checker sees each exact duplicate once, with the reading numbers
removed. It groups paraphrases on the same page and keeps separate problems
at the same location apart. Every finding must belong to exactly one group.
The checker can mark a group supported, uncertain or refuted.

Read `summary.md` for the conclusions and `diagnostics.json` for the original
evidence and individual fixes. A source such as `2.1` means the first
finding in reading two of that batch. Support counts one vote per successful
reading, including empty readings in the denominator. The same model can
repeat a mistake. Check even a unanimous claim against the rules.

- Add `--reference FILE` to give the checker a UTF-8 excerpt or computed
  evidence you can share. Changing just that file reuses the readings.
- Raise `--samples` to extend a run. Use a new `--series` for fresh reads.
  Keep the same output directory to reuse completed work. Use a separate
  directory from the page review below.
- The viewer and pixel limits below apply. The sampler processes batches in
  order. Use `--batch-size 1` to isolate pages or up to six to share context.
  Each batch has its own prefix. A changed image, text or goal invalidates
  the whole batch.
- Invalid replies get one retry. Failed readings and unresolved grouping
  give a nonzero exit. After a grouping failure, the raw findings remain
  available. Rerun to fill the gaps.

Use `--focus 'Can the reader locate the transfer station?'` to replace the
general games rubric with one criterion. `--goal` instead keeps that rubric.
Use `--perspectives all` for seven reader roles or name a comma-separated
selection. `--views image,text,both` compares the available evidence.
For `--views before,after --answer-page N`, select one batch containing both
the question and its answer. Before readings hide page N and later pages.
The checker sees the union of supplied text and images, by page.

To use the same criteria across all the readings, add one or more skills.
For example, `--skill 'mathematical-exposition#Diagrams'` selects just the
Diagrams section of the game's writing guide. `--skill typst-paper-pipeline`
includes the whole guide. A name resolves inside the games checkout. For
another skill, give the path to its `SKILL.md`. Reviewers get the selected
text as guidance. They cannot run its commands or load linked files.

Add `--context FILE` for each UTF-8 background document. Every reader and
the checker receive these files and the selected skill text, including in
image-only and before-answer reviews. Keep solutions in `--reference FILE`
for the checker alone. Inspect `materials` and `reference` in `plan.json`
before sending anything. Changes to shared material invalidate both stages.
The blind benchmark excludes supplements.

`--hint 'The arrow may point to the wrong square'` creates a baseline and a
hinted reading for every requested sample. The hint follows the shared prefix
as a hypothesis. Baselines reuse the same cached readings as an unpaired run.
The checker gets no hint instruction; findings can still repeat its content.
Compare the arms in `index.html` or `distribution.md`. A hint can increase
agreement by suggesting an answer, so a higher count does not prove a defect.

Repeat `--focus` to ask several questions about the same inputs. Repeat
`--hint` to test separate hypotheses. Each task gets one baseline and one
reading per hint, never a combined hint. All focuses share the `--jobs` limit;
rendering and text extraction happen once. Each focus has its own batches,
checks and counts. Adding a hint reuses the existing baseline and hint caches.

```sh
just review-samples book/Games-Phone.pdf --pages 3-6 --out .state/multiplex \
  --focus 'Can I trace the word?' --focus 'Are the rules clear?' \
  --hint 'Check the diagonal.' --hint 'Check repeated squares.' \
  --perspectives novice,editor --repeats 2
```

`--repeats 2` assigns two complete cycles through the selected roles and views
for each focus. It replaces `--samples`; the two flags cannot be combined.
The example plans four tasks per focus, each with three readings: 24 readings
plus checking calls. Inspect `plan.json` before adding `--live`.
There can be at most eight focuses, eight hints and 512 readings across all
focuses and hint arms per page batch. The benchmark accepts one focus.

With `--adaptive --wave-size 3 --patience 2`, inspect three tasks per wave
(six readings with one hint, nine with two). Stop after two waves add no supported, unrejected
findings, after covering every role/view pair within each focus. `--samples` sets the ceiling.
This stopping rule measures these readings, not exhaustive coverage.

A live run also writes `distribution.json`, `distribution.md` and an offline
`index.html` dashboard. Rebuild them from a saved report without model calls:

```sh
just review-distribution .state/boggle-samples/diagnostics.json --out .state/distribution
just review-benchmark --out .state/boggle-trial
```

The benchmark renders seven blinded Boggle variants locally. Add `--live`
to sample them and write `scores.json` and `scores.md`. Scores describe this
small trial; inspect the individual errors before generalizing.

Record a reviewed false alarm using its issue ID from the report:

```sh
just review-reject .state/boggle-samples/diagnostics.json \
  --ledger .state/boggle-samples/dispositions.json --reject ISSUE_ID \
  --reason 'The arrow follows the legal diagonal move.'
```

The next sampler run applies the ledger without changing model evidence.
Rejected findings remain visible and do not count as adaptive discoveries.
A changed page or criterion requires reviewing the rejection again.

Sampling leaves the source and revision history alone. Use the comparison
below to decide whether a proposed fix helped.

## Compare both editions

Use Python 3.12 or later, uv, just, and Poppler’s `pdfinfo` and `pdftoppm`.
Run this from the checkout. A dry run renders the pages locally and plans
the page requests before retries and history checks. It makes no model calls
and leaves history alone. Use a separate directory to keep your last report.

```sh
just review-pages peggle/peggle-phone.pdf peggle/peggle.pdf \
  --pages 1-2 --out .state/pilot --dry-run
```

For a live review, name one observable goal. Run the same command after
each rebuild. Keep the PDF paths and output directories stable.

```sh
just review-pages peggle/peggle-phone.pdf peggle/peggle.pdf \
  --pages 1-2 --jobs 3 --out .state/pages --history .state/peggle \
  --goal 'Explain what counts as a win before using the win probability.'
```

The page range applies to each PDF. Omit it for full coverage.
The same page number can contain different material in the two editions.
Check the selection before starting a comparison. Each page competes
against its previous version in the same edition.

Open `summary.md` in the page directory for evidence and suggested fixes.
Open `history.md` in the history directory for decisions, retained PDFs and
the next edit limit. The tool never edits the source or restores a file
over your working copy. A successful command can report a decision to stop.
Inspect the decision before carrying on.

## Where the pages go

The default is [Pydantic AI with Codex](https://ai.pydantic.dev/models/openai-codex/)
using `openai-codex:gpt-6.3-astra` and your existing Codex login.
[OpenRouter](https://ai.pydantic.dev/models/openrouter/) is opt-in.
Set `OPENROUTER_API_KEY` outside the command and pass
`--model openrouter:VENDOR/MODEL` with a model that accepts images and
native JSON schemas. A bare name such as `--model gpt-6.3-astra` selects
the separate `codex exec` adapter. A provider failure never switches providers.

Live requests send rendered pages, instructions and skill excerpts to the
selected provider. Comparisons also send the reader goal. Use only documents
you can share with that provider. Keep reports, caches and snapshots local.
The three roles share a model and can share a blind spot. Check claims
against the underlying data or proof.

## What gets reread?

The math, typography and Typst reviewers cover the selection separately.
Phone pages fit a 375 × 760 viewport and desktop pages fit 1280 × 800.
Check the inferred mode in the report. Use `--viewer phone` or
`--viewer desktop` to override it for the whole command.

On a first read, a request takes up to six images or 1.6 million rendered
pixels. After an edit, the typography reviewer rereads the changed page.
On phones, the math and layout reviewers also see its odd/even partner if selected. A desktop
spread already contains both halves. An unselected page stays out.
Use `--batch-size 1` to isolate individual pages or a larger fixed count
to cache whole batches. Changing one pixel invalidates its entire fixed batch.

With `--history`, check `last-run.json` in the history directory for all calls
and images in this invocation. It separates page reviews, era checks and
paired votes. If nothing changed or the task is closed, the script can skip
the review entirely. The previous page report then stays in place.

The `work` entry in `report.json` covers just the page judges. Native requests
include reported token counts, even for a malformed answer. A reviewer gets
one retry for invalid output. If the provider fails, `unreported` counts
attempts whose usage may be missing. A zero in a partial total does not mean
those calls were free. The CLI adapter has no token meter.

The renderer checks cached PNGs against their recorded hashes. A changed
PDF can require new renders even if the judges can reuse every assessment.

## What counts as progress?

1. The first complete report freezes a baseline, the goal, the model and
   the review instructions. A baseline has yet to win a comparison.
2. A separate judgment samples up to two changed pages from each version.
   It records one strength to preserve. A new purpose, such as turning a
   teacher’s reference table into a beginner’s puzzle, can start a new era.
   The pages must change, the supplied goal or page scope must change, and
   the judge must agree in both orders. Each era keeps its own baseline.
   If pagination changes while the task stays the same, the tool records
   `PAUSE`. Restore comparable pages. Each distinct pause uses a turn
   from the six-change allowance. An identical retry reuses the decision.
3. Within an era the judge sees each changed page against the retained one
   in both orders. The revision must win both times on every changed
   page. The judge applies only the goals relevant to that pair.
   A tie, disagreement, extra error on a page or a return to an older
   design ends the comparison before the judge sees any remaining pairs.
4. After an improvement that still needs work, the maximum number of
   changed pages halves in each viewing mode, down to one. This limits
   the scope of the next edit. It cannot measure how much changed inside
   one page. There are at most three comparisons per era and six recorded
   changes after the initial baseline across the history. Repeating the
   same input does not buy another vote.

For separate jobs, run `just review-pages` without history and pass its
`report.json` to `just review-history REPORT --out DIR --goal '…'`.
To run one fixed pass without era detection, use `just review-pass start`
and `just review-pass compare` with the report and a separate output
directory. Give the goal only at the start. Both history commands use
POSIX file locks. Retry an interrupted review with the same inputs.
