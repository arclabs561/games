---
name: "typst-paper-pipeline"
description: "Use when building or reviewing Typst papers, phone PDFs or diagrams. Check what a figure claims, read it at delivery size, and verify reproducible output."
compatibility: Building the editions requires an arclabs561/games checkout, uv and the bundled Typst build script.
---

# Typst paper pipeline

## Build

- Use `uv run tools/typst_vendor.py <doc>.typ --all`. Its inline dependency metadata and
  lock file select the compiler. It vendors imported Universe packages when the registry
  is unreachable. Use `--help` for cache paths and rendering options.
- For a standalone drawing, use `uv run tools/typst_vendor.py <drawing>.typ --svg`.
  Keep its source beside the SVG and check the result inside its destination page.
- Keep existing package versions while revising a paper. Before an upgrade, read the
  changelog and compile a representative figure. A new version alone is no reason to migrate.

## Choose the picture

1. Name the inference the reader should make from the figure. A board may explain a move,
   a graph may show a transition, and a plot may expose a pattern needing proof.
2. Trace that inference against the rules or data. Check all outcomes when arrows imply a
   complete list. Tenzi can jump from eight matches to ten in one roll. An adjacent-only
   chain suggests a different process even when its caption mentions the missing jumps.
3. For a game tree, label who acts and what they can see at each branch. In Hanabi, trace
   who draws the last card and which player still has a turn to give the clue. A branch
   chosen using a hidden hand cannot illustrate a playable policy.
4. Choose a package for that job. Fletcher handles labeled transitions, trees and proof
   dependencies. CeTZ handles geometric construction. Lilaq plots computed data. Codly
   formats code. A table or two sentences may explain the result with less work for the reader.
5. Draw a small complete example before expanding. The three outcomes from eight Tenzi
   matches show the rule more clearly than a compressed row of nine states.
6. Give each table or figure a numbered caption in smaller type. Use the first sentence
   for the finding and the rest to explain marks, units or the comparison. In a sequence,
   follow one object through every panel. Say whether a mark is an observation, an estimate
   or a representative. If a figure draws only some
   of the items, say how many it leaves out.
7. Read the rendered desktop pages in order after a structural edit. Check the phone edition
   separately. Revisit every page affected by a changed break. Keep the motivating example
   with its figure and the defining sentence with its equation.

## Editions

- Every paper should build three editions from one source, as Erase does:
  - print (US letter);
  - phone, a narrow page readable at a phone's size (`sys.inputs.edition == "phone"`);
  - HTML, where drawings become inline SVG through `html.frame`.
- The `papers` job and `just papers` read the same list in `book/catalog.json`.
  PDFs and HTML are build outputs and stay out of Git. CI builds the PDFs, checks their pages
  and compares the book's page index with the committed file. A `papers-YYYY-MM-DD` tag
  releases them, and every page links to the newest release.
- For a new paper, start with `tools/study.typ` or the closest existing paper. Add a
  chapter, index entry and worked check to the catalog. Keep the assumption that can
  change the conclusion beside the claim. Give the check a real, runnable test.
- Run `just book` and `just book-check`. From each changed chapter, follow the paper,
  check and reading links in both editions. Verify that a failed proof or missing example
  stops the checks. A successful build alone cannot establish the printed theorem.
- For a notebook selection, check the
  examples against the saved results with `pytudes-style-analysis`. Label the selection
  separately from the complete reference.

Read the densest table and smallest diagram labels at phone page width, without zooming.
Check their actual size after scaling. Below 9 pt, split tables with repeated headers or
stack diagram branches and reasons. Erase's elimination funnel needs a vertical phone
layout to keep each rejected modulus beside its reason. Recheck page flow after the change.
When delivery is through the mobile app, link the PDF directly. Test HTML separately in a browser.

## Text shared with the README

To see which fragments a paper prints, search it for `shared` and for local wrappers such as
`sh("open")` in Cannonballs. A fragment may serve the README alone, as the Cannonballs results
table does. Check the phone and print branches separately.

- Write each shared part once, as Markdown in `<game>/docs/<name>.md`. Numbers are
  placeholders into the results file the game's scripts write, `<game>/results.json`:
  `{{deals.stuck}}` (commas added), `{{x.share:.4f}}`, `{{lists.found:and}}`; the formats are
  listed in `tools/sync_docs.py`.
- The README holds each part between `<!-- shared:<name> -->` and `<!-- /shared -->`;
  `uv run tools/sync_docs.py` fills them, and a test fails when a README is out of date.
- The paper reads the filled section out of the README, so formatting happens once:
  `#import "/tools/shared_docs.typ": shared, fmt`, `#let readme = read("README.md")`,
  `#shared(readme, "open")`. It renders with cmarker 0.1.10 (MIT); Markdown tables come out in
  the house style, and `shared(..., columns: (1fr, 1.2fr, 1.2fr))` sets the widths.
- Paper-only words go in `<!--raw-typst ...-->` comments, which GitHub hides: cross-references
  such as `Proved<!--raw-typst  (@thm-big)-->`. Keep links absolute and images out of fragments.
- `typst_vendor.py` compiles with the repository as root, so `/tools/...` and `../README.md`
  resolve; plain `typst compile` needs `--root .`.
- Numbers the paper writes in its own prose come from `json("results.json")` with `fmt`, not
  typed by hand. A whole-number placeholder and `fmt` print the same digits.
- What cmarker does not do well: inline math needs a converter (mitex 0.2.7 works, but splits
  `10^{18}` into `1 0^18` in the HTML edition), so fragments use Unicode (`n²`, `−`, `×`,
  `10<sup>18</sup>`); Markdown column alignment is lost; a long table must be allowed to break
  on the phone edition (`show figure: set block(breakable: phone)`, `placement: none`), and the
  phone rule that scales wide tables skips tables whose columns are all `1fr`.
- When moving text out of a README, check that no number was lost:
  `uv run tools/numbers_kept.py <game> <before> --paper <doc>.html` after building `--all`.
  Use the commit immediately before the move. The remote branch may be many studies behind.

## House style that worked

- Start from the closest paper's fonts and margins. Check line length in the rendered
  edition before changing them. Long lines and repeated hyphenation make proofs harder to follow.
- Set math in NCM Math Regular to match the text weight:
  `#show math.equation: set text(font: "New Computer Modern Math", weight: 400)`. Typst's default
  is the Book weight, visibly heavier than NCM text. Check with `pdffonts`.
- Use the paper's restrained ink and blue palette unless a quantity needs more colors.
  Pair color with labels, line styles or shapes so the meaning survives grayscale.
- Theorem-like environments as `figure(kind: "thm")` with one shared counter and bold labels.
  Statements upright when young readers are in the audience (long italic passages tire them); proofs end with a filled ∎ pushed right (`#h(1fr)$qed$`).
- Tables: no vertical rules, three horizontal rules, header on top, caption above. One quantity
  per column (do not mix "cleared" and "all but 1 in N" in one column). Keep the last column short
  and move long remarks into the caption; give the widest text column `1fr`, not `auto`, or the
  others get squeezed into one-word lines. Bold the row the reader should find first.
- Use one notation for the same object across tables (spaced digits `0 0 0 0 6 7 7`, not digit
  strings in one table and spaced digits in another).
- codly for listings: no zebra stripes, light border, muted line numbers.
- `#show math.equation.where(block: false): box` so inline formulas never break across lines.
- Captions: centered when they fit on one line, otherwise a justified paragraph
  (`layout(size => if measure(it).width <= size.width {...} else {...})`).
- Keep side boxes quiet and label their purpose consistently.

## fletcher techniques worth reusing

Read the gallery shipped with the pinned version in the configured package cache.
- `node(enclose: (<a>, <b>, ...))` with a dashed stroke and light fill to group a subtree.
- Edge labels on the line (`label-side: center`) to show values flowing up an expression tree.
- Label the kind of proof on its edges or boxes. Explain any added color meaning in the
  caption, and avoid reusing a color that already identifies a drawn object.
- Use the existing `fitw` helper to catch overflow. Inspect the scaled result. If labels
  become unreadable, change the layout or split the figure before reducing type further.
- Callout notes as `node(..., stroke: none)` next to the group, with a curved arrow
  (`bend: -25deg`) when there is room. Anchor arrows on real nodes or on columns that have width:
  fractional coordinates between empty columns collapse to a lone arrowhead.
- Orthogonal tree edges (`(from, "|-", mid), (mid, "-|", to)`) for org-chart-style trees.
- Keep layouts free of long detour edges. If one node needs edges from everywhere, consider
  taking it out of the diagram and naming its dependencies in the caption.

## Layout

Keep the first worked example and the picture needed to follow it on the same
page. Check the actual phone page before looking ahead. Move navigation or
background prose first if the picture spills. Keeping a caption attached to
a picture still leaves the reader stranded if the example is on the previous page.

- Figures stay with their words by default (no `placement`). Use `placement: auto` or
  `place(auto, float: true)` only when an unbreakable block would otherwise leave a big hole.
- Put a lead-in sentence and its display in one `block(breakable: false, width: 100%)`.
- A short explanatory box and its picture can sit side by side in a `grid`.
- Label appendices as appendices: `#set heading(numbering: (..n) => "Appendix " + numbering("A.", ..n.pos()))`
  after `#counter(heading).update(0)`, plus a `show ref` rule that renders references to those
  headings as "Appendix A" (a numbering function otherwise leaks "Appendix A." into references).
- Decide the break before appendices by looking: `#pagebreak(weak: true)` is right when the first
  appendix table would otherwise leave a large hole, wrong when it leaves a page with two lines.
  Re-check after every change in length or font size.
- A figure introduced as the next thing to read must stay with its introduction. If it needs
  to float, introduce it by reference and use `placement: auto`.
- Small appendix tables can drop to 10 pt (`show figure.where(kind: table): set text(size: 10pt)`
  after the appendix marker) to keep them on the page they belong to.
- Numbers with thousands separators inside math need quotes: `$"66,045"$`.
- Do not draw meaning with bare glyphs (a "|" between card groups looked misplaced and was
  unclear). Label things in words instead (HAND / CENTER).
- Margin notes: a `place` written before a paragraph is its own flow item, so when the paragraph
  moves to the next page the note stays behind. Anchor the note inside the paragraph instead:
  `box(place(top + left, dx: <text width + gap>, dy: -5.5pt, note))` as the first thing on the
  line, with no space or newline between it and the text. The `dy` puts the note's first
  baseline on the text's. Keep the plain `place(right, dx: ..., dy: 2.7pt, note)` form only for
  a note that precedes a block (a theorem or proof).
- Long numbered headings ("Appendix B. ...") wrap with a hanging indent as wide as the number.
  `#set heading(hanging-indent: 0pt)` makes them wrap flush left.
- For "Sections 1 to 5", use `#ref(<label>, supplement: none)` for each number.
- Keep a short final list (Sources) together with its heading in `block(breakable: not-print)`,
  so the last page never holds one stray bullet. Do not make a captioned table breakable to
  save space: its caption can be stranded at the bottom of the previous page.
- A table may need `placement: none` in print and `placement: auto` on the narrow edition; pass
  the edition flag to `placement`.
- After moving sections, rebuild and read the outline (`pdftotext | grep` for headings and
  theorem numbers); figure and proposition numbers shift, and comments in code that cite them
  must follow.

## Numbers, data and ports

- The script that computes a document's numbers also writes a CSV next to the `.typ`; plots
  read it with `csv("x.csv", row-type: dictionary)`. A test checks that the committed CSV is
  exactly what the script writes, so a figure cannot drift from the code.
- When porting from LyX or TeXmacs, preserve the original argument and qualifications.
  Compare equations term by term and recompute quoted results. A missing differential or
  exponent can survive conversion and still produce plausible-looking mathematics.
- In markup `<` starts a label: write `\<0.001%` in a table cell.
- An ordinal built from a formula breaks badly at a line end; keep it whole with
  `#box[$(k + 1)$th]`.
- Fletcher self-loops use `edge(<a>, <a>, "-|>", bend: 130deg, loop-angle: 90deg)`.
  Check whether loop labels collide or shrink after fitting the whole diagram.

## Visual QA procedure

1. Make contact sheets with `pdftoppm -r 45 -png doc.pdf p` and PIL, or an available
   PDF renderer. Look for empty page bottoms, distant figures, stranded headings and crowded pages.
2. Open the rendered pages themselves. Read phone pages at roughly 360 px wide, then inspect
   each changed figure, deal and dense table at full size. Check label collisions, arrowheads,
   clipping, formula breaks and whether the figure explains the stated inference. Contact
   sheets show page flow but cannot establish small-label legibility.
3. Follow the picture without its surrounding paragraph. Check starting state, direction,
   axes, units and legend. Restore a missing condition in the figure or its caption. Then
   read the paragraph and picture together for contradictions and unnecessary repetition.
4. Extract text with `pdftotext` or an available PDF library and compare it with the previous
   edition. Check lost symbols, changed numbers, broken links and shifted references.
   Word boxes help detect overflow, but they do not establish that a drawing is understandable.
5. Rebuild after fixes and inspect every page whose layout moved, including adjacent pages.
   For HTML, open the rendered page at phone and desktop widths and check math and SVGs.
6. Rebuild from the source using the repo's pinned compiler, packages and fonts. A PDF records
   no build date, so two builds of one source must have the same bytes.
7. When collecting several PDFs, check destinations as well as appearances. The questions
   and notebooks both define `boggle` and `contents`. Resolve each local link in its own
   source before joining the books. Test the destination page after the merge. A perfect
   visual match can still send the reader to the wrong chapter.

## Comparing revisions

When available, use the Workbench skill `review-samples` for repeated readings,
multiple questions or a comparison with and without a hint. The CLI also works
without Workbench. The option `--skill 'typst-paper-pipeline#Layout'` gives
the readers and checker just the layout criteria.

For discovery on one version, preview `just review-samples PDF --pages 1-4 --out .state/samples`.
Add `--live` to send the page images
and extracted text to the selected provider. Inspect the grouped findings and
check the strongest objections against a legal move or a calculation. Use
`--reference FILE` to recheck a claim against supplied evidence without repeating
the readings. The sampling report cannot advance or reopen a revision history.

1. For a repeated visual review, run `just review-pages` with both PDF paths,
   `--out .state/pages --history .state/edition --goal "…"`. Name one reader task
   that can fail. Use `--dry-run` first to check the selection and viewing modes.
   Live runs send page images to the selected provider. Follow `docs/review.md`
   in the checkout for provider choice, costs and scope.
2. Read the displayed pages yourself. Check a reported contradiction against the
   source. A correction can change which pages face each other. Keep pagination
   comparable or inspect the new flow before continuing.
3. Rerun after rebuilding. Keep the same history for the same task. Check
   `last-run.json` for work across all stages. When pagination changes, match up the
   old and new pages before spending another turn. A repeated `PAUSE` on the same
   pages gives no new evidence.
4. Respect a stop even if a reviewer suggests more work. Check the retained PDF before replacing
   anything. If a reviewer is mistaken, record the evidence separately.

## Constraints and completion

- Preserve existing text and derivations outside the requested change. Drop a diagram only
  after checking what information its replacement must retain.
- Do not infer readability from successful compilation, extracted text or a contact sheet.
  If an edition could not be opened, report its visual review as incomplete.
- Stop when claims and drawings agree, both PDF sizes are readable, links work and the build
  reproduces. Fix a named defect on each further pass. Avoid polishing cycles without a finding.
- `mathematical-exposition` owns the explanation and proof. `results-readme` owns the entry
  page and shared results. `pytudes-style-analysis` owns notebook calculations. This skill
  owns typesetting, package choice, output builds and visual inspection.
