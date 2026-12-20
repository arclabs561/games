#import "/tools/shared_docs.typ": fmt
#let S = json("sampling.json")
#let T = json("twenty.json")
#let D = json("difficulty.json").exact
#let M = json("multiset_counts.json").direct
#let pct(n, d, digits: 2) = str(calc.round(100 * n / d, digits: digits)) + "%"
#import "/tools/editions.typ": phone, fitw, html-css
#context if target() == "html" { html.elem("style", html-css) }
// HTML has no align: keep the content, drop the alignment (CSS centers figures and drawings)
#show align: it => context if target() == "html" { it.body } else { it }

// ---------- look ----------
#set document(title: "Twenty Ways, One Forbidden Center", date: none)
#set page(..if phone { (width: 4.4in, height: 7.6in, margin: (x: 0.32in, top: 0.42in, bottom: 0.55in)) }
  else { (paper: "us-letter", margin: (x: 1.55in, y: 1.1in)) }, numbering: "1")
#set text(font: "New Computer Modern", size: 12pt)
#show math.equation: set text(font: "New Computer Modern Math", weight: 400)
#show math.equation.where(block: false): box
#set par(justify: true, leading: 0.6em, spacing: 1em)
#set heading(numbering: "1.")
#show heading: set block(above: 1.4em, below: 0.7em)
#show heading: set text(hyphenate: false)
#show heading: set par(justify: false)
#show table: it => block(breakable: false, it)
#set table(stroke: none)
#show figure.caption: set text(size: 10pt)
#show figure.caption: set par(justify: not phone)
#show link: set text(fill: rgb("#0072B2"))
#show math.equation.where(block: true): it => if phone { fitw(it) } else { it }
#context if target() == "html" {
  html.elem("h1")[Twenty Ways, One Forbidden Center]
} else {
  align(center, text(18pt, weight: "bold")[Twenty Ways, One Forbidden Center])
}
#align(center, emph[Drive Ya Nuts])

= Seven nuts

In *Drive Ya Nuts*, arrange seven hexagons with one in the middle and six around it. Each piece has the numbers 1 through 6, one on each side. Turn and move the pieces until every touching pair of sides has the same number. You may rotate a piece, but may not turn it over.

#figure(image("figures/puzzle.svg", width: if phone { 82% } else { 68% }),
  caption: [The original puzzle in its one solution. Read numbers counterclockwise. Colors identify numbers. Check the six joins around the center and the six joins between outer pieces.])

This original set has exactly one solution once turns of the whole board count as the same solution. A different set has twenty solutions, yet its most orderly-looking piece can never be the center. The obstruction fits on two neighboring edges.

= Can A go in the center? <sec-center>

Here are seven different pieces, named A through G. Read each row counterclockwise around its piece, starting at 1. The row can wrap from its last number back to its first. Rotating a piece changes where the row starts but keeps the circular order.

#table(columns: (auto, 1fr), inset: (x: 8pt, y: 5pt),
  table.hline(), table.header([Piece], [Numbers around its sides]), table.hline(stroke: 0.5pt),
  ..T.nuts.enumerate().map(((i, row)) => (("A", "B", "C", "D", "E", "F", "G").at(i), row.map(str).join("  "))).flatten(), table.hline())

*Try it.* Put A in the center. Can you fill even the two neighboring positions facing its 3 and 4? You can settle that question without placing the other four pieces.

Fix A's rotation. A piece facing its 3 must turn its own 3 inward. That determines its rotation, so its edge toward the neighbor facing 4 is the number immediately *before 3* in its row. On the piece facing 4, the joining edge is the number immediately *after 4*.

#figure(image("figures/center-obstruction.svg", width: 100%),
  caption: [B facing 3 and C facing 4. Both match the center. Their common edge shows 2 on one side and 5 on the other. The table below explains why changing either outer piece cannot repair the mismatch.])

#table(columns: (auto, 1fr, 1fr), inset: (x: 6pt, y: 5pt),
  table.hline(), table.header([Piece], [Before 3], [After 4]), table.hline(stroke: 0.5pt),
  ..T.nuts.slice(1).enumerate().map(((i, row)) => {
    let k = row.position(x => x == 3)
    let j = row.position(x => x == 4)
    (str.from-unicode(66 + i), str(row.at(calc.rem(k + 5, 6))), str(row.at(calc.rem(j + 1, 6))))
  }).flatten(), table.hline())

Every entry in the second column is even. Every entry in the third is odd. The joining values can never agree, whatever two pieces you choose. Therefore A cannot be the center.

The odd and even labels simply name two disjoint sets. Swap 1 and 2 everywhere. The parity pattern disappears, yet the mismatches survive.

= Which way must A face?

Move A to the rim. Can its 3 face inward now?

Look again at the point where the three pieces meet in the drawing. The argument only used the three edges meeting there. Whichever piece is in the center, A's corner between 3 and 4 can never sit at such a point. Its corner between 6 and 1 has the same problem. Look back at the rows for B through G. Every number before 6 is odd, and every number after 1 is even.

Both ends of the side facing inward are points where three pieces meet. So neither 3 nor 4 can face inward, and neither can 6 or 1. *Only 2 and 5 remain.*

Now exchange 1 with 4, 2 with 5, and 3 with 6 everywhere at once. A turns into itself after a half turn. Starting each row again at 1, B exchanges with F, C with D, and E with G. We have the very same seven pieces. Every solution with A facing 2 gives one with A facing 5. Applying the exchange twice gets the original back.

Look at the B and F rows. Their two counts trade places. The same goes for C and D, and for E and G.

#let inward(i, label) = T.rings.filter(r => r.first() == i and T.nuts.at(i).at(r.position(x => x == 0) - 1) == label).len()
#table(columns: (1fr, auto, auto, auto), inset: (x: 4pt, y: 4pt),
  table.hline(), table.header([Center], [A faces 2], [A faces 5], [Total]), table.hline(stroke: 0.5pt),
  ..range(1, 7).map(i => (str.from-unicode(65 + i), str(inward(i, 2)), str(inward(i, 5)), str(T.center_counts.at(i)))).flatten(),
  table.hline(stroke: 0.5pt), [Total], ..(2, 5).map(x => str(range(1, 7).map(i => inward(i, x)).sum())), [#T.rings.len()], table.hline())

To check just the first column of counts, choose one of six centers, put A against its 2, then order the other five pieces. Each has only one rotation that matches the center. Check the joins around the rim, including the last one back to A. That takes $6 times 5! = 720$ orders. Ten work. The exchange supplies ten more and proves we missed none.

The old seven-hexagon drawing in `solver.py` gives a placement order that works even without the symmetry. Choose any center, fix its rotation, and place the outer pieces in order, rejecting mismatches as soon as they appear. The exhaustive check in `twenty.py` covers all $7 times 6! = 5,040$ orders. The file `twenty.json` records every success.

= Would turning the pieces over help?

Make paper copies you can read through the back. Put A in the middle. B facing 3 and a reversed D facing 4 now agree on 2. That disposes of our proof. Does it dispose of the conclusion?

Face A up with 1 at the top. This loses no solutions because we can reflect an entire arrangement and turn the board. Starting at 1, fill the rim in the order of A's numbers. At each step, try both faces of every unused piece. Turn it to match A. Keep it only if it also agrees with the last piece placed, when there is one.

#let paths = T.reversible_rim
#assert.eq(paths.map(p => p.len()), (12, 19, 40, 32, 3, 0))
#assert.eq(paths.at(4), ("FCDeb", "GCDeb", "GFdBE"))
Each partial arrangement has a unique predecessor obtained by taking off its last piece. Trying every extension therefore counts each possibility exactly once. The numbers left after successive placements are #paths.map(p => str(p.len())).join(", ", last: " and "). Here are all three ways of getting as far as the fifth piece. A lowercase letter means a flipped piece.

#table(columns:(1fr,auto,auto,auto), inset:(x:4pt,y:4pt),
  table.hline(), table.header([Places 1 to 5],[Left],[Need],[Beside 6]),table.hline(stroke:.5pt),
  [F C D e b],[G],[6],[1 or 4],
  [G C D e b],[F],[6],[5 or 2],
  [G F d B E],[C],[2],[3 or 4],table.hline())

The last piece must face its 6 inward. In either of the first two rows the fifth piece also asks it for a 6. It has only one. In the third row we need a 2 next to the 6 on C. Its neighbors are 3 and 4. We cannot even reach the seam that closes the ring.

The file `twenty.json` records every partial path. A #link("https://github.com/arclabs561/games/blob/main/tools/prove_book.py")[second check] lets a solver choose all seven positions and orientations at once, with twelve matching seams. It finds a ring when the center is free and rules one out when the center must be A. For the rest of the paper we return to the original face-up rule.

= Three different ways to draw a puzzle

How lucky was the designer to find a set with one solution? First say how the set was drawn.

A piece's six numbers have $6!$ orders. Its six rotations describe the same piece, leaving $6! / 6 = 120$ pieces. Choose seven different pieces, without assigning positions. There are #fmt(S.all_sets) such sets. The full enumeration finds #fmt(S.solvable_sets) solvable sets and #fmt(S.unique) with exactly one solution.

#table(columns: (1fr, auto), inset: (x: 6pt, y: 6pt),
  table.hline(), table.header([Draw uniformly from], [One solution]), table.hline(stroke: 0.5pt),
  [All seven-piece sets], [#pct(S.unique, S.all_sets, digits: 3)],
  [Solvable seven-piece sets], [#pct(S.unique, S.solvable_sets)],
  [Completed arrangements], [#pct(S.unique, S.solved_arrangements)], table.hline())

In the third row, draw a completed arrangement and take it apart. A set with ten solutions can be drawn ten ways. A set with one solution can be drawn one way. This experiment gives extra weight to sets with many solutions.

Suppose three boxes A, B and C have zero, one and two solutions. Draw a box uniformly and the chance of one solution is 1/3. Reject unsolvable boxes and it becomes 1/2. Draw an arrangement and the available tickets are B, C, C. It returns to 1/3.

For the actual pieces, the last denominator is #fmt(S.solved_arrangements) arrangements. The three percentages share the same numerator. We do not know which drawing rule, if any, the manufacturer used.

#if phone {
  let rows = csv("exact_counts.csv", row-type: dictionary)
  let counts = (:)
  for r in rows { counts.insert(r.solutions, int(r.sets)) }
  figure({
    set text(size: 10.5pt)
    set par(justify: false)
    table(columns: (48pt, 1fr, 83pt), inset: (x: 3pt, y: 1pt),
      align: (right, left, right),
      table.header([Solutions], [Number of sets], []),
      table.hline(stroke: 0.5pt),
      ..range(21).map(k => {
        let n = counts.at(str(k), default: 0)
        let color = if k == 1 { rgb("#b44825") } else { rgb("#245796") }
        (text(weight: if k in (0, 1, 20) { "bold" } else { "regular" }, str(k)),
          if n == 0 { text(fill: rgb("#666666"))[none] }
          else { block(width: calc.log(n, base: 10) / 11 * 100%, height: 7pt, fill: color) },
          if n == 0 { [0] } else { text(weight: if k in (0, 1, 20) { "bold" } else { "regular" }, fmt(n)) })
      }).flatten(), table.hline(stroke: 0.5pt))
  }, caption: [Every set of seven different pieces, grouped by its number of solutions. Bar lengths show the base-ten logarithm of each positive count. No set has 17, 18 or 19 solutions, but 360 have twenty.])
} else {
  figure(image("figures/distribution.svg", width: 100%),
    caption: [The exact distribution over sets of seven different pieces. The vertical axis is logarithmic. Most sets cannot be solved. Conditional on being solvable, one solution is the usual case.])
}

= What the enumeration promises

Counting all sets separately would repeat much of the same work. The program instead builds rings of matching pieces around the fixed center 1, 2, 3, 4, 5, 6. It finds #fmt(D.distinct) rings with seven different pieces. Renaming the labels reaches every possible center. Grouping arrangements by their piece sets then gives the number of solutions of each set.

The complete table's largest count is twenty, attained by 360 sets. There is a second, smaller check on that row. Apply all 720 renamings of 1 through 6 to the example in @sec-center. They produce #T.orbit_size distinct sets. Two renamings preserve it, the identity and the swaps 1 with 4, 2 with 5, and 3 with 6 made together. Each set therefore appears twice among the renamings.

This direct check proves that these 360 sets have twenty solutions. The claim that no further set has twenty, and none has more, still rests on the full enumeration. The small certificate cannot establish that global maximum on its own.

Rotations, reflections and renamings play different roles. Rotating an individual nut does not make a new piece. Turning the whole board does not make a new solution. Renaming all labels defines an equivalence between sets. Reflection is not an allowed move of a piece. Reflecting every piece gives another puzzle with a corresponding solution for each original solution. The counts here do not identify sets by reflection as an additional rule.

= Can 120 rings mean twenty solutions?

Put two identical nuts in the box. Here is Peter Taylor's 120-ring example from 2019 after relabeling. Read each nut counterclockwise, starting at 1.

#align(center)[
  #raw(M.maximizers.first().nuts.slice(0, 4).join("  ")) \
  #raw(M.maximizers.first().nuts.slice(4).join("  "))
]

Write an X on the back of one of the two copies of 123456. A search that tracks the X counts forty arrangements. In each, exchange the two copies. You have changed where the X is, yet the face of the puzzle looks exactly the same. Rub out the X and there are twenty solutions.

Where do the 120 rings come from? Rename the numbers in every possible way and pool the solutions of all the resulting puzzles. Keep just the rings whose center reads 123456. Call that count $r$.

Suppose $s$ renamings preserve the seven pieces, including their multiplicities. Each different puzzle then arises $s$ times among the 720 renamings. There are $720/s$ different puzzles, each with the same $k$ solutions. Across the class, all 120 centers occur equally often. A renaming that takes one center to another gives a bijection between their rings. Hence
$ r = (720/s times k)/120, quad k = (r s)/6. $

#table(columns: (1fr, auto, auto, auto), inset: (x: 5pt, y: 4pt),
  table.hline(), table.header([Puzzle], [$r$], [$s$], [$k$]), table.hline(stroke: 0.5pt),
  [Seven different pieces in @sec-center], [#M.maximizers.last().rings], [2], [#M.maximum],
  [Two copies of 123456 above], [#M.maximizers.first().rings], [1], [#M.maximum], table.hline())

The same calculation works for all #fmt(M.classes) solvable classes with repeats allowed. Exactly #fmt(M.classes_by_solutions.at("1")) have one solution. Three classes reach twenty. The two with a repeated piece are mirror images of each other. The one with seven different pieces is its own mirror after a renaming.

*Why can't we simply halve the number of classes to count mirror pairs?* Reverse every piece and look up the resulting class. Exactly #fmt(M.self_mirrors) come back to themselves. Those count once each and the rest pair off. That gives #fmt(M.classes_up_to_reflection) classes if we identify mirrors. This comparison changes the catalog of puzzles. A player still cannot turn a piece over.

= Is the original hard?

With the specified solver and its look-ahead rule, the original uses #D.look_ahead.original search steps. Among sets with one solution, #pct(D.look_ahead.below, D.look_ahead.total) need fewer. Remove that one look-ahead rule and the original uses #D.plain.original steps, with #pct(D.plain.below, D.plain.total) needing fewer. Its position moves from one side of the median to the other.

A step counts a partial placement that passes the solver's checks, including dead ends. The search continues until it has found every solution. The reported size adds the complete searches starting from each of the six sides of every possible center. Those conventions make the statistic comparable under renaming and reflection.

A human may stop after the first solution, use the local obstruction above, notice repeated edge patterns or choose a different order of centers. None of that behavior is measured. These counts compare two algorithms on a specified population. Calling them a ranking of how hard the puzzles feel would go beyond the evidence.

= What can be checked quickly

The original set and the twenty-solution example can be checked quickly. CI checks the global enumeration through smaller puzzles, saved totals and samples.

- `twenty.py` lists all #T.rings.len() solutions and checks all 720 label renamings. The parity table can be read directly from the seven pieces.
- `figures.py` and `solver.py` independently solve the original set. The tests require exactly one solution and regenerate the drawings.
- `sampling.py` reads the distribution and computes the three denominators. Its tests also check the three-box example by hand.
- The enumeration method is checked against direct counts for four- and five-sided pieces. The six-sided totals and sampled sets are cross-checked. CI does not repeat the full six-sided enumeration.

From the repository root, run the small checks:

#text(size: if phone { 8pt } else { 9pt })[```sh
uv run pytest tests/test_drive_ya_nuts_twenty.py \
  tests/test_drive_ya_nuts_sampling.py \
  tests/test_drive_ya_nuts_figures.py \
  tests/test_drive_ya_nuts_multisets.py
```]

The full distribution requires a larger run:

#text(size: if phone { 8pt } else { 9pt })[```sh
uv run --group drive_ya_nuts python \
  -m drive_ya_nuts.exact --check 3000
uv run --group drive_ya_nuts python \
  -m drive_ya_nuts.multisets
```]

The second command counts the classes at each solution total a second way, using Burnside's lemma. It counts the fixed multisets separately at each total before averaging over renamings. The tests also try every distinct placement of the three record holders, treating identical pieces as interchangeable.

Why can't a puzzle have twenty-one solutions? The two forbidden corners restrict one particular puzzle. A proof of a general bound without enumerating the rings remains open here.

= Sources and provenance

The first solver commit in November 2016 already asks for the distribution and includes the seven-hexagon sketch. The complete distinct-piece enumeration arrived in November 2026.

- Stan Isaacs, #link("http://www.math.rwth-aachen.de/~Martin.Schoenert/Cube-Lovers/Stan_Isaacs__drive_ya_nuts.html")[Drive Ya Nuts], Cube Lovers. Source of the original piece orders.
- Jaap Scherphuis, #link("http://www.jaapsch.net/puzzles/circus.htm")[Circus Seven / Drive Ya Nuts]. The physical puzzle and relatives.
- Peter Taylor, #link("https://gist.github.com/pjt33/54c97c5fca7e872cfb2dcd003f9b1728")[enumeration of solvable classes with repeated pieces], 2019.
- #link("https://math.stackexchange.com/questions/3306917/how-many-essentially-different-drive-ya-nuts-puzzles-exist")[How many essentially different Drive Ya Nuts puzzles exist?], Mathematics Stack Exchange, 2019. The distinct-piece question that motivates the class count.

Computed figures in this note read `sampling.json`, `twenty.json`, `difficulty.json` and the SVGs generated from the exact tables.
