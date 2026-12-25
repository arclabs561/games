#import "@preview/fletcher:0.5.8" as fletcher: node, edge
#import "@preview/lilaq:0.6.0" as lq
#import "@preview/codly:1.3.0": codly, codly-init
#import "/tools/shared_docs.typ": shared, fmt, million, section
#import "@preview/cmarker:0.1.10"

// Numbers that the README also quotes come from results.json, which erase/report.py writes.
// The rules, the table of results, the checks and the open questions are the README's shared
// sections (from erase/docs/, filled by tools/sync_docs.py), so the paper and the README agree.
#let R = json("../results.json")
#let readme = read("../README.md")
#let S = R.simulated
#let play = R.exact_play
#let variants = R.variants
#let division = variants.division
#let deck = R.whole_deck
#let hand-facts = R.hand_features
#let missed = variants.zero_hand - variants.caught_zero
#let no-zero-hand = R.deals.stuck - variants.zero_hand
#let share(k, n, digits: 2) = str(calc.round(100 * k / n, digits: digits)) + "%"
// a simulated share as a percentage with one decimal, and its 95% half-width
#let pct(k, n) = {
  let s = str(calc.round(100 * k / n, digits: 1))
  (if s.contains(".") { s } else { s + ".0" }) + "%"
}
// a probability with four decimals: 0.71 -> 0.7100
#let dec4(x) = {
  let (a, b) = (str(calc.round(x, digits: 4)) + ".").split(".").slice(0, 2)
  a + "." + (b + "0000").slice(0, 4)
}
#let pm(k, n) = pct(1.96 * calc.sqrt(k / n * (1 - k / n) / n) * n, n)
// a percentage stored in results.json, with d decimals: dp(96.9, 2) -> 96.90
#let dp(x, d) = {
  let (a, b) = (str(calc.round(x, digits: d)) + ".").split(".").slice(0, 2)
  a + "." + (b + "0" * d).slice(0, d)
}
#let PM = R.plus_minus


#import "/tools/editions.typ": phone, vis, visb, fitw, wide, html-css
// a floating block in print, an ordinary one in HTML
#let floated(body) = context if target() == "html" { body } else { place(auto, float: true, clearance: 1.2em, body) }
// two things side by side in print, one above the other on a phone or in HTML
#let beside(a, b, right: 64mm) = context if target() == "html" { a; b } else if phone { stack(spacing: 1em, align(left, a), align(center, b)) } else {
  grid(columns: (1fr, right), column-gutter: 10pt, align: (left + horizon, center + horizon), a, b)
}
#let diagram(..args) = visb(fitw(fletcher.diagram(..args)))
// a displayed formula with words for a screen reader (PDF /Alt on the Formula tag)
#let eqalt(alt, eq) = math.equation(block: true, alt: alt, eq.body)
#let lqd(..args) = visb(fitw(lq.diagram(..args)))


#context if target() == "html" { html.elem("style", html-css) }
// HTML has no align: keep the content, drop the alignment (CSS centers figures and drawings)
#show align: it => context if target() == "html" { it.body } else { it }

// ---------- look ----------
#set document(title: "Can You Always Make Ten?", date: none)  // no date: every build is identical
#set page(..if phone { (width: 4.4in, height: 7.6in, margin: (x: 0.32in, top: 0.42in, bottom: 0.55in)) }
  else { (paper: "us-letter", margin: (x: 1.55in, y: 1.1in)) }, numbering: "1")
#set text(font: ("New Computer Modern", "Noto Serif CJK JP"), size: 12pt)  // about 72 characters per line; the katakana font is in fonts/
#show math.equation: set text(font: "New Computer Modern Math", weight: 400)  // Regular, to match the text weight (the default is Book)
// ragged right on the phone: justifying a line of about 50 characters opens wide gaps
#set par(justify: not phone, leading: 0.6em, spacing: 1em)
#set heading(numbering: "1.")
#show heading.where(level: 1): set block(above: 1.6em, below: 0.8em)
#show heading.where(level: 2): set block(above: 1.2em, below: 0.6em)
// appendix headings read "Appendix A. ..."; references to them read "Appendix A"
#show ref: it => {
  let el = it.element
  if el != none and el.func() == heading and type(el.numbering) == function {
    box(link(el.location(), [Appendix #numbering("A", ..counter(heading).at(el.location()))]))  // box: never break "Appendix B"
  } else { it }
}
#show link: set text(fill: rgb("#0072B2"))
#show raw.where(block: true): set text(size: 8.5pt)
#show figure.caption: set text(size: 10pt)
// one-line captions centered, longer ones set as a justified paragraph
#show figure.caption: it => context if target() == "html" { it } else { layout(size => {
  if measure(it).width <= size.width { align(center, it) } else { set par(justify: not phone); align(left, it) }
}) }
#show math.equation.where(block: true): it => if phone { fitw(it) } else { it }
// tables with a 1fr column fill the width they get, so lay those out at 4.8in; tables
// of auto columns keep their natural width (up to 7in) and are scaled down whole
// the shared table of results (tools/shared_docs.typ) fills the width it gets and breaks across pages
// tables labeled <phone-breaks> use the phone's own width
#show table: it => if phone and it.at("label", default: none) not in (<shared-table>, <phone-breaks>) {
  let fr = type(it.columns) == array and it.columns.any(c => type(c) == fraction)
  wide(it, w: if fr { 4.8in } else { 7in })
} else { it }
#show figure.caption: set par(justify: not phone)
#show heading: set text(hyphenate: false)
#show math.equation.where(block: false): box
#show: body => context if target() == "html" { body } else { codly-init(body) }
#codly(zebra-fill: none, stroke: 0.5pt + luma(205), fill: luma(251), radius: 2pt,
  number-format: n => text(fill: luma(160), size: 7.5pt, str(n)), display-name: false, display-icon: false)
#show figure.where(kind: table): set figure.caption(position: top)
#show figure.where(kind: table): set block(breakable: false)
#set table(stroke: none, inset: (x: 6pt, y: 4pt))
#show table: set par(justify: false)
#show table.cell.where(y: 0): set text(weight: "semibold")

#let red = rgb("#D55E00")   // Okabe-Ito palette: colorblind-safe
#let blue = rgb("#0072B2")
#let green = rgb("#009E73")
#let amber = rgb("#a15c00")
#let orange = rgb("#E69F00")
#let purple = rgb("#AA4499")   // uses the big-hands theorem
#let slate = rgb("#5b6770")    // neutral: puzzle boxes
// darker shades of the same hues for text: the Okabe-Ito colors are for lines and fills, and
// as text on white they fall below 4.5:1 (vermilion 3.9:1, green 3.4:1)
#let redtext = rgb("#A04500")    // 6.3:1
#let greentext = rgb("#007A5A")  // 5.3:1

#let tag(label, col) = vis(box(
  inset: (x: 3pt, y: 1.5pt), radius: 2pt, baseline: 1.5pt,
  fill: col.lighten(88%), stroke: 0.4pt + col,
  text(size: 7.5pt, fill: col, weight: "medium", label),
))
#let proved = tag("proved", green)
#let computed = tag("computed", amber)
#let certified = tag("certified", blue)
#let usesbig = tag([uses #ref(<thm-big>)], blue)

// theorem-like environments share one counter and can be referenced with @label
// statements may break across pages; wrap a short one in block(breakable: false) if a display strands
#show figure.where(kind: "thm"): set block(breakable: true)
#show figure.where(kind: "thm"): it => block(
  width: 100%, breakable: true, above: 1.2em, below: 1.1em,
  align(left)[*#it.supplement #it.counter.display(it.numbering)*#it.body],
)
// statements upright: long italic passages tire young readers
#let env(kind, title: none, italic: false, body) = figure(
  kind: "thm", supplement: kind, numbering: "1", outlined: false,
  [#if title != none [ (#title)]*.* #if italic { text(style: "italic", body) } else { body }],
)
#let definition = env.with([Definition], italic: false)
#let lemma = env.with([Lemma])
#let theorem = env.with([Theorem])
#let proposition = env.with([Proposition])
#let corollary = env.with([Corollary])
#let proof(title: [Proof], body) = block(above: 0.7em, below: 1.2em)[_#title._ #body#h(0.6em)#h(1fr)$qed$]

// playing cards
#let card(v, middle: false, loud: false) = box(
  width: 1.55em, height: 2.15em, radius: 2.5pt, baseline: 0.65em,
  stroke: 0.7pt + (if middle { blue } else { luma(70) }),
  fill: if middle { blue.lighten(90%) } else { white },
  align(center + horizon, text(weight: "bold", fill: if loud { redtext } else { black }, str(v))),
)
#let cards(..vs, middle: false) = vs.pos().map(v => card(v, middle: middle)).join(h(2.5pt))
// a deal: hand and center side by side, each named underneath (no bare divider glyph)
#let deal(hand, ctr) = visb(box(grid(
  columns: 2, column-gutter: 16pt, row-gutter: 4pt, align: center,
  cards(..hand), cards(..ctr, middle: true),
  text(7.5pt, fill: luma(100), tracking: 0.06em)[HAND], text(7.5pt, fill: blue.darken(10%), tracking: 0.06em)[CENTER],
)))
// labeled small puzzles, two to a row
#let minis(narrow: false, ..sets) = align(center, visb(grid(columns: if narrow and phone { 2 } else { 4 },
  column-gutter: if narrow and phone { 5pt } else { (5pt, 2.2em, 5pt) }, row-gutter: 0.6em, align: if narrow and phone { left + horizon } else { horizon },
  ..sets.pos().enumerate().map(((i, s)) => (text(size: 10pt)[(#"abcdefgh".at(i))], box(cards(..s)))).flatten())))

// diagram helpers, in the style of the fletcher gallery: pastel fill, same-hue stroke
// dashed: a result that uses the theorem on big hands, so the kind of box is not told by color alone
#let blob(pos, label, tint: luma(50%), dashed: false, ..args) = node(pos, align(center, { set par(justify: false); label }),
  fill: tint.lighten(88%), stroke: if dashed { (paint: tint, thickness: 0.8pt, dash: "dashed") } else { 0.8pt + tint },
  corner-radius: 4pt, inset: 6pt, ..args)
#let op(pos, sym, name) = node(pos, sym, shape: circle, fill: luma(96%), stroke: 0.6pt + luma(40%), radius: 3.2mm, name: name)
#let cardnode(pos, v, name, loud: false) = node(pos, text(weight: "bold", fill: if loud { redtext } else { black }, str(v)),
  shape: rect, corner-radius: 2.5pt, width: 6mm, height: 8mm, fill: white,
  stroke: 0.7pt + (if loud { red } else { luma(40%) }), name: name)
#let res(c, body) = text(8.5pt, fill: c, body)


#let ms(..xs) = "{" + xs.pos().map(str).join(", ") + "}"

#let hour(pos, v, c, name) = node(pos, text(weight: "bold", str(v)), shape: circle, radius: 4.2mm,
  fill: c.lighten(85%), stroke: 0.9pt + c, name: name)
#let note(pos, body, c: luma(30%)) = node(pos, text(9pt, fill: c, body), stroke: none)

// a margin note, after the graffiti in Concrete Mathematics: a short aside beside the text.
// Print: set in the right margin. Phone and HTML have no margin, so it becomes a small indented line.
#let mnote(inline: false, body) = context if target() == "html" {
  html.elem("p", attrs: (class: "mnote"), body)
} else if phone {
  block(above: 0.5em, below: 0.7em, inset: (left: 1.2em), text(size: 9.5pt, style: "italic", fill: luma(38%), body))
} else {
  let note = block(width: 1.2in, {
    set align(left)
    set par(justify: false, leading: 0.45em)
    set text(size: 8pt, style: "italic", fill: luma(38%))
    body
  })
  // inline: anchored to the first line of the paragraph it opens, so it follows that paragraph across pages
  // and its first baseline matches the text's. Otherwise it sits just before the block that follows.
  if inline { box(place(top + left, dx: 5.56in, dy: -5.5pt, note)) }
  else { place(right, dx: 1.36in, dy: 2.7pt, note) }
}

// a short quotation under a section heading, set to the right
#let epigraph(quote, source) = context if target() == "html" {
  html.elem("blockquote", attrs: (class: "epigraph"), { quote; html.elem("footer", source) })
} else {
  block(sticky: true, width: 100%, above: 0.2em, below: 1.3em, align(right, block(width: if phone { 88% } else { 68% }, {
    set par(justify: false, leading: 0.5em)
    set text(size: 10pt)
    align(right, emph(quote))
    v(-0.35em)
    align(right, text(size: 9pt, fill: luma(35%), source))
  })))
}

// ---------- boxes for the young reader ----------
// One quiet style, two labels: "Idea" explains a tool where it is first used; "Try it" invites the reader in.
#let sidebox(label, col, title, body) = context if target() == "html" {
  html.elem("aside", attrs: (class: "box " + lower(label).replace(" ", "")), {
    html.elem("span", attrs: (class: "boxlabel"), upper(label))
    if title != none { [ ]; strong(title) }
    parbreak()
    body
  })
} else { block(
  breakable: false, width: 100%, above: 1.1em, below: 1.1em,
  inset: (left: 10pt, right: 9pt, y: 7pt), radius: (right: 3pt),
  fill: col.lighten(90%), stroke: (left: 2.2pt + col),
  {
    set par(justify: false, leading: 0.55em, spacing: 0.6em)
    set text(size: 10.5pt)
    text(size: 9pt, weight: "bold", fill: col.darken(35%), tracking: 0.04em, upper(label))
    if title != none { h(0.5em); text(weight: "bold", title) }
    parbreak()
    body
  },
) }
#let idea(title, body) = sidebox("Idea", orange, title, body)
#let tryit(body) = sidebox("Try it", slate, none, body)
// a puzzle in the puzzles section: plain, no box
#let puzzle(body) = context if target() == "html" { body; parbreak() } else {
  block(breakable: false, width: 100%, above: 1.2em, below: 1.2em, { set par(justify: false); body }) }
// six boxes for the eleven card values: seven cards cannot all sit alone
#let pigeon(hand) = visb(fitw(grid(columns: 6, column-gutter: 5pt, row-gutter: 3pt, align: center,
  ..range(6).map(k => box(width: 3.9em, height: 2.9em, radius: 3pt, fill: luma(97.5%),
    stroke: (paint: luma(55%), dash: "dashed", thickness: 0.6pt),
    align(center + horizon, cards(..hand.filter(v => calc.quo(v, 2) == k))))),
  ..range(6).map(k => text(7.5pt, fill: luma(100), if k == 5 [10] else [#(2 * k) or #(2 * k + 1)])),
)))
// which card values each family allows: solid = any number, dashed = at most one in all, faded = none
#let vcard(v, kind) = box(width: 1.45em, height: 1.9em, radius: 2.5pt, baseline: 0.6em,
  stroke: if kind == "in" { 0.9pt + black } else if kind == "one" { (paint: luma(40%), dash: "dashed", thickness: 0.7pt) } else { 0.5pt + luma(86%) },
  fill: if kind == "in" { luma(93%) } else { white },
  align(center + horizon, text(weight: "bold", fill: if kind == "out" { luma(55%) } else { black },
    if kind == "out" { strike(stroke: 0.7pt + luma(55%), str(v)) } else { str(v) })))
#let familypic = visb(fitw(grid(columns: 2, column-gutter: 10pt, row-gutter: 6pt, align: (right + horizon, left + horizon),
  text(9pt)[3-family], range(11).map(v => vcard(v, if calc.rem(v, 3) == 0 { "in" } else { "out" })).join(h(2pt)),
  text(9pt)[4-family], range(11).map(v => vcard(v, if calc.rem(v, 4) == 0 { "in" } else if calc.odd(v) { "one" } else { "out" })).join(h(2pt)),
)))

// a group of cards erased together, with the arithmetic underneath
#let grp(hand, ctr: none, expr) = vis(box(
  stroke: 0.6pt + luma(65%), radius: 4pt, inset: (x: 5pt, top: 5pt, bottom: 4pt),
  stack(spacing: 4pt,
    [#cards(..hand)#if ctr != none [#h(3pt)#card(ctr, middle: true)]],
    align(center, text(9.5pt, expr))),
))

// a small wastebasket, drawn rather than borrowed
#let bin(size: 11pt) = vis(box(baseline: 15%, width: size * 0.95, height: size, {
  place(polygon(fill: luma(93%), stroke: 0.6pt + luma(35%),
    (0pt, 0.12 * size), (0.95 * size, 0.12 * size), (0.8 * size, size), (0.15 * size, size)))
  place(line(start: (-0.06 * size, 0.12 * size), end: (1.01 * size, 0.12 * size), stroke: 0.9pt + luma(35%)))
  for x in (0.33, 0.475, 0.62) {
    place(line(start: (x * size, 0.3 * size), end: (x * size, 0.86 * size), stroke: 0.4pt + luma(55%)))
  }
}))

// ---------- title ----------
#context if target() == "html" {
  html.elem("h1")[Can You Always Make Ten?]
  html.elem("p", attrs: (class: "subtitle"))[The game of Erase]
  html.elem("p", attrs: (class: "date"))[November 2026]
} else [
  #align(center)[
    #set par(justify: false)
    #text(size: 21pt, weight: "bold")[Can You Always Make Ten?]
    #v(2pt)
    #text(size: 11.5pt, style: "italic")[The game of Erase]
    #v(4pt)
    #text(size: 9.5pt, fill: luma(90))[November 2026]
  ]
]

#v(4pt)
#epigraph[“Can you do Addition?” the White Queen asked. “What's one and one and one and one and one and one and one and one and one and one?”][Lewis Carroll, _Through the Looking-Glass_]

= The game <sec-game>

Your score in Erase is the number of cards you have left. The lowest total over five rounds wins. Try the deal in the companion instructions for Game 9 of _Math Fact Fluency_ by Jennifer Bay-Williams and Gina Kling. Those instructions add shared center cards. The original teacher page uses seven dice or cards without a center and scores the sum left.

You hold the seven white cards. The four blue center cards can be used again.

#align(center, deal((4, 4, 6, 9, 5, 8, 5), (7, 5, 1, 8)))

#mnote(inline: true)[The 8 wants a 2. The 4 wants a 6. Neither is left.]Erase $4+6$ and $5+5$, then the 9 with the center 1. The 4 and the 8 are left, so the score is 2.

#shared(readme, "rules")

#shared(readme, "reading")

Under that reading the same hand clears completely, in four groups that reuse the center 1 and 5:

#align(center, block(breakable: false)[
  #grp((6, 8, 4), $6 + 8 - 4$) #h(6pt)
  #grp((4, 5), ctr: 1, $4 + 5 + 1$) #h(6pt)
  #grp((9,), ctr: 1, $9 + 1$) #h(6pt)
  #grp((5,), ctr: 5, $5 + 5$)
])

#block(breakable: false)[
One calculation also clears all seven cards:
$ (4 + 6) + (5 - 5) times 4 times 8 times 9 = 10. $
]
The $5 - 5$ is 0, and multiplying by it throws the 4, 8 and 9 away. @fig-tree, in @sec-model, draws this calculation as a tree.

Making every hand clear is a separate aim from winning. Under the printed rules, taking pairs from your hand before using the center minimizes your score. Without center cards every order of pairing leaves the same cards, so the center is what makes this a choice. Suppose your opponent follows the rule. If you had been picking any legal pair at random, following it too improves the outcome of #dp(100 * R.printed_random_change.improved, 2)% of five-round matches on the same deals. If you had been taking every center match first, which leaves the most cards of any order, the figure is #dp(100 * R.printed_policy_change.improved, 2)%. These counts compare specified policies. They cannot establish which rules teach children more.

With $+$, $-$ and $times$, about one deal in #fmt(R.deals.one_in) is stuck. On those deals no card can be erased. Every other deal clears in a single group. The worked proof in @sec-stuck needs only arithmetic. @sec-big proves the general result.

= The answer at a glance

How often does a deal leave you stuck? @tab-readings compares readings of “more than 2 cards.” Each group can use one center card at most unless the row says “no limit.”

#figure(
  caption: [Deals that cannot be cleared with perfect play. Each row is exact for the stated deck and operations. Parity explains most of the $+$ and $-$ row (@prop-parity).],
  table(
    columns: (1fr, auto, auto),
    align: (left, right, right),
    table.hline(stroke: 0.6pt),
    table.header([Reading of the rules], [Cards 0 to 10], [Cards 1 to 10]),
    table.hline(stroke: 0.4pt),
    [Pairs only, as printed], [#dp(R.pairs.zero.percent, 2)%], [#dp(R.pairs.no_zero.percent, 2)%],
    [Addition only], [#dp(R.addition.zero.percent, 2)%], [#dp(R.addition.no_zero.percent, 2)%],
    [Addition only, no limit], [#dp(R.addition_any_center.zero.percent, 2)%], [#dp(R.addition_any_center.no_zero.percent, 2)%],
    [$+$ and $-$], [#share(play.zero.plus_minus, play.zero.total, digits: 3)], [#share(play.no_zero.plus_minus, play.no_zero.total, digits: 3)],
    [*$bold(+)$, $bold(-)$, $bold(times)$*], [*1 in #fmt(R.deals.one_in)*], [*1 in #million(R.no_zero.one_in)*],
    [$+$, $-$, $times$, 4 wild kings], [1 in #fmt(R.wild.one_in)], [1 in #million(R.wild.no_zero_one_in)],
    [$+$, $-$, $times$, no limit], [1 in #fmt(int(calc.round(play.zero.total / hand-facts.any_center.zero)))], [1 in #million(play.no_zero.total / hand-facts.any_center.no_zero)],
    [$+$, $-$, $times$, $div$], [1 in #million(play.zero.total / division.fraction.first())], [none],
    [$+$, $-$, $times$, $div$, no limit], [none], [none],
    table.hline(stroke: 0.6pt),
  ),
) <tab-readings>

#idea[exact and simulated numbers][An _exact_ number comes from a proof, or from counting every case, such as all #fmt(R.deals.total) possible deals. A _simulated_ number comes from dealing #fmt(S.zero.deals) random deals and counting what happens, the way you might estimate how often a coin lands heads by tossing it many times. The $plus.minus$ after a simulated number, or a range in brackets, says how far luck could plausibly have moved it.]

The table counts hands of seven cards with four center cards. Other players can’t change your options. The center cards stay put.

Allow division and any number of center cards and every deal clears. With addition alone, most deals leave cards behind even under perfect play. With $+$, $-$ and $times$, almost every deal clears, but a player still has to find the moves. Taking every pair in your hand and then every match with the center costs almost a quarter of the solvable deals. Which step does the damage? @sec-play separates them.

How rare is one deal in #fmt(R.deals.one_in)? If you dealt yourself a hand every minute, day and night, you would wait about twenty weeks, on average, to see a stuck one.

= A hand you cannot erase <sec-stuck>

#block(breakable: false)[
  #align(center, deal((4, 4, 4, 4, 8, 8, 8), (3, 7, 8, 9)))

  #tryit[Make 10 from some of the white cards, with or without one blue card, using $+$, $-$ and $times$ but not $div$. Give it two minutes before reading on.]
]

Most attempts land near 10: $8 + 8 - 4$ gives 12, $4 times 4 - 8$ gives 8, $8 + 3$ gives 11, and $9 + 4 - 4$ gives 9. You can make 9 and you can make 11, but never 10, as long as you only add, subtract and multiply. Dividing changes that: $8 + 8 div 4 = 10$.

This deal has no 0 in it, so it is stuck whether the deck starts at 0 or at 1. The center 3 and 7 make 10 together, but a group may use only one center card.

#idea[what a proof is][Trying calculations can only show that we have not found 10 _yet_. A proof shows that 10 can _never_ come out, however the cards are combined. The proof below does not try calculations one by one. It finds a property that every calculation keeps and that 10 does not have.]

#mnote(inline: true)[Tame numbers: 7, 8, 9, then 11, 12, 13. Ten is missing!]The proof needs one new word. Call a whole number _tame_ if it is odd or a multiple of 4. Negative numbers, the numbers below zero that a thermometer shows on a freezing day, count too, so $-3$ and $-4$ are tame. Ten is not tame.

#proposition(title: [a dead deal])[
  In this deal, using $+$, $-$ and $times$, no set of your cards, with or without one center card, makes 10. Not a single card can be erased.
] <prop-dead>

#proof[
  A set of cards here holds only 4s and 8s from the hand, plus perhaps one center card, which is an 8 or odd. Any part of the calculation that avoids the odd card is a multiple of 4, because multiples of 4 stay multiples of 4 under $+$, $-$ and $times$. Now follow the odd card up through the calculation. Adding or subtracting a multiple of 4 keeps it odd. Multiplying it by a multiple of 4 gives a multiple of 4, which then stays one. So every value such a set can make is tame, and none is 10.
]

#floated(beside(
  idea[remainders and clocks][Divide a whole number by 4 and keep the remainder: 10 is $2 times 4 + 2$, so it leaves 2; 13 leaves 1; 8 leaves 0. The remainders go round like the hours on a four-hour clock. We write $10 equiv 2 space (mod 4)$ and read it as “10 leaves the same remainder as 2 when divided by 4.” Negative numbers fit too: $-1$ is one hour before 0, the same place as 3. Mod 7 the clock has seven hours, and so on.],
  [#figure(
  alt: "A clock with four hours: 0 at the top, 1 on the right, 2 at the bottom and 3 on the left. Hours 0, 1 and 3 are green: multiples of 4 land on 0 and odd numbers on 1 or 3. Hour 2 is marked: 10 lives here.",
    diagram(
    spacing: (8mm, 6.5mm), edge-stroke: 0.7pt + luma(65%),
    hour((1, 0), 0, green, <h0>), hour((2, 1), 1, green, <h1>),
    hour((1, 2), 2, red, <h2>), hour((0, 1), 3, green, <h3>),
    edge(<h0>, <h1>, bend: 35deg), edge(<h1>, <h2>, bend: 35deg),
    edge(<h2>, <h3>, bend: 35deg), edge(<h3>, <h0>, bend: 35deg),
    note((1, -0.62), [multiples of 4]),
    note((1, 2.62), [10 lives here], c: redtext),
  ),
    caption: [A four-hour clock. Multiples of 4 sit at 0, odd numbers at 1 or 3. Every value the cards of @prop-dead can make lands on a green hour; 10 lands on 2.],
  ) <fig-clock>],
))

The proof never asks what a calculation _does_ with the cards, only what kind of number can come out. A well-known puzzle is solved the same way. Cut two opposite corners off a chessboard: can dominoes, each covering two neighboring squares, cover the 62 squares left? Every domino covers one dark and one light square, and the two corners cut off have the same color, so they cannot. You stop trying tilings and count colors instead.

= Playing it for real <sec-play>

The numbers in @tab-readings are about perfect play on one hand. A few practical points change how it feels at the table.

*When should you stop taking pairs?* Under the printed rules, take every pair in your hand first. The order matters when you hold both numbers of a ten and the center shows just one of them, in #dp(100 * R.printed_choices.matters_rate, 2)% of hands. Spotting the tens matters more. A player who never notices $3 + 7$ keeps #dp(R.printed_choices.forgotten_pair_costs, 2) extra cards a hand, against #dp(R.printed_choices.worst_order_costs, 2) for taking every center match first. A 3 can only go with a 7. If a solution uses two different copies, swap them. If both cards would use the center, pair them directly. The center stays available either way. Now allow $+$, $-$ and $times$.

#block(breakable: false, width: 100%)[
  This deal can be cleared, but one easy ten too many loses it. Can you clear it?
  #align(center, deal((3, 3, 4, 7, 8, 8, 8), (1, 2, 6, 6)))
]

Take $3+7$ from your hand. Use the center 6 for $4+6$ and the center 2 twice for $8+2$. You have a 3 and an 8 left. Take $8+2$ once more and the 3 is stranded. Instead use the center 1 for $3+8-1$. You can reuse the 2 as often as you like. The last 8 is the only partner left for the 3.

To measure the cost of each instruction, start each row with the same solvable deals. Obey that row, then play as well as possible. In the first row you may choose the best pair. If none is available, play freely. In the second row the order cannot matter, since each value has only one complement.

#let loss(key, digits) = (play.zero, play.no_zero).map(d => share(d.at(key), d.solvable, digits: digits))
#figure(
  kind: table,
  caption: [Share of solvable deals lost. Each row includes the losses above it. The last row costs #fmt(play.zero.greedy_stranded) of #fmt(play.zero.solvable) deals on the deck with zeros.],
  [#table(
    columns: (1fr, auto, auto), align: (left, right, right),
    table.hline(stroke: 0.6pt),
    table.header([Take first], [0 to 10], [1 to 10]),
    table.hline(stroke: 0.4pt),
    [One hand pair if possible], ..loss("first_pair_stranded", 3),
    [All hand pairs], ..loss("hand_pairs_stranded", 2),
    [All hand pairs, then all center matches], ..loss("greedy_stranded", 2),
    table.hline(stroke: 0.6pt),
  ) <phone-breaks>],
)

Can even the first pair be fatal? Hold #box[3 3 3 3 4 6 9] with #box[6 6 9 9] in the center. The only pair is $4+6$. Take it and _every_ remaining card is divisible by three. Keep the 4 and you can play $4+3+3+(3-3) times 6 times 9$. The rarest mistake in the table has a short proof.

*Two pairs buy one safe move.* If the hand contains two disjoint pairs, take _any_ hand pair. Five cards remain, still containing a pair. Of the 1,550 legal five-card multisets containing a pair, all but #box[1 5 8 9 9] clear without help. Even that one clears with any single center value. For instance, with a 1 in the center, use $5 times (1+1)$ and $9+9-8$. This is a finite check (`tests/test_erase.py`). It also explains why choosing the best first pair gives no advantage over choosing arbitrarily.

The guarantee ends there. Hold #box[1 2 3 4 7 8 9] with four tens in the center. Take $3+7$. Now $1+9$ leaves $8+4-2=10$. But $2+8$ leaves #box[1 4 9], which the solver checks cannot clear even with a reusable 10.

*Small groups are nearly always enough.* Counting the center card in the group size, groups of at most three clear #share(play.zero.total - play.zero.at_most_3, play.zero.total) of deals. Groups of at most four clear #share(play.zero.total - play.zero.at_most_4, play.zero.total). Without zeros the two shares are #share(play.no_zero.total - play.no_zero.at_most_3, play.no_zero.total) and #share(play.no_zero.total - play.no_zero.at_most_4, play.no_zero.total).

*When do brackets matter?* Take the hand #box[0 0 0 0 1 1 1] with #box[1 2 2 4] in the center. The three ones and center 4 make $(1+1) times (4+1) = 10$. Add the four zeros to that expression to clear the hand. A four-card limit would leave them behind. Try it as a running total, combining one new card at each step. A zero either does nothing or restarts the calculation. With a center 1 or 2 the magnitude stays below ten. Adding or subtracting the 4 gives at most seven by the end. Multiplying by 4 after at most two ones gives at most nine, and multiplying after all three gives a multiple of four. Even a smaller group fails. Exactly #fmt(play.zero.brackets_only) otherwise solvable deals need brackets. On the deck without zeros every solvable deal admits running totals.

*Spotting a stuck deal.* Counting odd cards is a scan for the $+$ and $-$ game. With $times$ allowed, two scans do the same job. First: is every card on the table, yours and the center's, a 0, 3, 6 or 9? Second: are your cards all 0s, 4s and 8s, apart from at most one odd card, with no 2, 6 or 10 in the center, and no odd center card if you hold an odd one? If either answer is yes, nothing can be erased, and you can say so before trying a single sum (@def-families; @fig-families draws the two scans). With cards 1 to 10 these two scans find every stuck deal (@prop-oneten). With cards 0 to 10 the first three rows of @tab-shapes find about 95% of stuck deals. The other modular tests catch most of the rest. The hands all five tests miss have several zeros and too little material.

*If your table plays differently.* House rules vary, and the sheet leaves several points open. @tab-house collects what each choice changes.


*Keeping it a game.* With full arithmetic nearly every hand scores 0 _under perfect play_. The loss on the last center match shows how actual scores can differ. The authors' teacher materials emphasize explaining combinations of ten and missing addends, and de-emphasize scoring. If you want more deals where even perfect play leaves cards behind, restrict the arithmetic. With addition only, about #calc.round(100 - R.addition.zero.percent)% of hands clear, and with $+$ and $-$, about #calc.round(100 * (1 - play.zero.plus_minus / play.zero.total))%.

#let by-deck(zero, one) = [
  *0–10* #h(2pt) #zero \
  *1–10* #h(2pt) #one
]

#figure(
  // on a phone a float landed inside the first sentence of the next section
  placement: if phone { none } else { auto },
  caption: [House rules and what they change. Exact counts, rounded rates. Use $+$, $-$ and $times$ unless the row says otherwise.],
  table(
    columns: (0.62fr, 1fr),
    align: (left, left),
    table.hline(stroke: 0.6pt),
    table.header([If your table...], [...then]),
    table.hline(stroke: 0.4pt),
    [uses cards 1–10], [a stuck deal is 1~in~#million(R.no_zero.one_in), not 1~in~#fmt(R.deals.one_in) (@prop-oneten)],
    [allows $div$], [#by-deck[1~in~#million(play.zero.total / division.fraction.first()) stuck][Every deal clears] \ Requiring whole quotients changes neither result.],
    [has not met brackets], by-deck[Running totals lose #fmt(play.zero.brackets_only) solvable deals][No solvable deals lost],
    [keeps to groups of two or three cards], by-deck[#share(play.zero.total - play.zero.at_most_3, play.zero.total) clear][#share(play.no_zero.total - play.no_zero.at_most_3, play.no_zero.total) clear],
    [never lets a total drop below 0], [nothing changes with cards 0–10 (@sec-model)],
    [lets a 10 be erased by itself], [nothing changes with $+$, $-$, $times$. Under the printed pairs-only rules with cards 1–10, #dp(R.pairs.no_zero_lone_ten.percent, 2)% of deals are stuck instead of #dp(R.pairs.no_zero.percent, 2)%],
    [lets a group use several center cards], [#by-deck[1~in~#fmt(int(calc.round(play.zero.total / hand-facts.any_center.zero))) stuck][1~in~#million(play.no_zero.total / hand-facts.any_center.no_zero) stuck] \ See @thm-any.],
    [deals fewer than seven cards], [stuck deals become more common, and some are only partly stuck (@tab-sizes)],
    [adds wild cards], [#by-deck[1~in~#fmt(R.wild.one_in) stuck][1~in~#million(R.wild.no_zero_one_in) stuck] \ See @prop-wild.],
    [plays the original version: no center cards, and the score is the sum of the cards left], [pairs alone never clear a hand, since seven cards cannot all pair off. You can still score 0 if the only cards left are 0s. With $+$, $-$, $times$, #fmt(R.alone.stuck) of the #fmt(R.alone.total) hands are stuck, about 1~in~#fmt(R.alone.one_in), and the exception of @thm-big leaves one card],
    table.hline(stroke: 0.6pt),
  ),
) <tab-house>

= More puzzles <sec-puzzles>

These puzzles need more than one arithmetic operation. You can combine two cards, then combine their result with another card. Use $+$, $-$ and $times$ only, not $div$. The answers are in @app-answers; a computer checked each one.

#puzzle[
  *1. Three cards.* Make 10 with all three cards, using each once. No two of them make 10 on their own, so every answer takes two steps.
  #minis((2, 3, 4), (1, 2, 4), (3, 6, 8), (2, 4, 9))
]

#puzzle[
  *2. Four cards.* Make 10 with all four cards, using each once. This time no two or three of them make 10 on their own.
  #minis((2, 2, 2, 2), (1, 1, 1, 4), (3, 3, 8, 9), (4, 7, 9, 9))
]

#puzzle[
  *3. Three odd cards.*
  #align(center, deal((1, 2, 3, 4, 6, 7, 8), (2, 4, 6, 8)))
  (a) With only $+$ and $-$, why must one card be left over? Hint: count the odd cards. (b) Now allow $times$ as well, and erase all seven cards.
]

#puzzle[
  *4. No pairs.* No hand card makes 10 with only one other card, even with $times$, so every group needs three cards or more. Erase the whole hand.
  #align(center, deal((1, 1, 1, 3, 3, 6, 6), (3, 5, 6, 8)))
]

#puzzle[
  *5. Homemade.* Make 10 with all the cards of each hand. Two equal cards make a homemade 0, as $7 - 7$, and two cards that differ by 1 make a homemade 1, as $9 - 8$. One of them will tidy away the cards you do not need.
  #minis(narrow: true, (2, 5, 8, 9), (3, 5, 5, 7, 8, 9, 9))
]

#puzzle[
  *6. Challenge.* Every hand card is odd and every center card is even. Again no hand card makes 10 with only one other card. Erase the whole hand.
  #align(center, deal((1, 1, 3, 3, 3, 3, 5), (4, 6, 8, 8)))
]

= The plan <sec-plan>

The proof of @prop-dead used one trick. The next five sections turn it into a complete answer, using three ideas.

+ *Silent cards* (@sec-silent). Looking at remainders mod $m$, every card divisible by $m$ behaves like 0. If at most one or two cards are not silent, the possible results are few, and 10 may not be among them. The proof of @prop-dead is the case of the four-hour clock.
+ *The wastebasket* #bin() (@sec-waste). A real 0 can swallow any cards you don't need. Multiply them by 0 and add. So a hand containing a 0 can be cleared if _some_ of its cards, perhaps with one center card, make 10, and otherwise not at all.
+ *Big hands* (@sec-big). Seven or more nonzero cards almost always make 10 using every card. This is the longest argument, and its cases for seven cards fill @app-seven.

Only the second idea needs a 0 card. In a deck of cards 1 to 10 it drops out, and the other two still give the whole answer (@prop-oneten). @fig-map, in @sec-check, shows which result rests on which.


= The model <sec-model>

To prove things we need the game in precise terms.

#definition(title: [deals])[
  The deck has four cards of each value $0, 1, dots, 10$. A _deal_ $(H, C)$ is a hand $H$ of seven cards and a center $C$ of four further cards. Treating the 44 cards as distinct, there are $binom(44, 7) binom(37, 4) = #fmt(R.deals.total)$ deals, all equally likely.
]

#idea[bags of cards, and counting them][A _multiset_ is a bag in which repeats count: ${4, 4, 8}$ holds two 4s and an 8, and order does not matter. Curly brackets list what is in the bag. The number $binom(44, 7)$, read “44 choose 7,” counts the ways to pick seven cards out of 44 when order does not matter; it is 38,320,568. There are $binom(37, 4) = "66,045"$ ways to pick the four center cards from the 37 left, and multiplying the two gives the number of deals.]

#mnote(inline: true)[A 4 of hearts and a 4 of spades are different cards. Here both count as a 4.]Only card values matter, so deals with the same values form one _value pattern_. There are #fmt(play.zero.patterns) value patterns, and every count in this note adds up how many deals each pattern stands for (@app-count).

#definition(title: [expressions])[
  An _expression_ over a multiset $M$ of numbers combines all of them, each exactly once, using $+$, $-$, $times$ and brackets. Formally it is a binary tree with the elements of $M$ at the leaves and operations at the inner nodes. We write $V(M)$ for the set of values of all such expressions, and say that $M$ _makes 10_ if $10 in V(M)$. A _part_ of $M$ is a nonempty sub-multiset.
]

For example, $V({2, 5}) = {7, 3, -3, 10}$, so ${2, 5}$ makes 10. Making 10 always means using _every_ card; when only some cards are needed, we say that a part of $M$ makes 10. @fig-tree shows an expression over all seven cards of the sheet's hand, drawn as a tree.

#figure(
  alt: "An expression tree for the sheet's hand. A plus at the top joins 4 plus 6, worth 10, with a branch worth 0, in which 5 minus 5 is multiplied by 4, 8 and 9. The values passed up are 4, 6, 10; 5, 5, 0; 8, 9, 72; 4, 288; and 0.",
  diagram(
    spacing: (6.5mm, 7.5mm), edge-stroke: 0.7pt + luma(45%), mark-scale: 70%,
    node((2.2, -0.6), text(9.5pt)[$= 10$], stroke: none),
    op((2.2, 0), $+$, <t0>),
    op((0.5, 1), $+$, <tl>), cardnode((0, 2), 4, <t4a>), cardnode((1, 2), 6, <t6>),
    op((3.9, 1), $times$, <tr>),
    op((2.8, 2), $-$, <tm>), cardnode((2.3, 3), 5, <t5a>), cardnode((3.3, 3), 5, <t5b>),
    op((5, 2), $times$, <tx>), cardnode((4.4, 3), 4, <t4b>),
    op((5.6, 3), $times$, <ty>), cardnode((5.1, 4), 8, <t8>), cardnode((6.1, 4), 9, <t9>),
    edge(<t4a>, <tl>, res(luma(40%))[4], label-side: center), edge(<t6>, <tl>, res(luma(40%))[6], label-side: center),
    edge(<tl>, <t0>, res(greentext)[*10*], label-side: center, stroke: 1pt + green),
    edge(<t5a>, <tm>, res(luma(40%))[5], label-side: center), edge(<t5b>, <tm>, res(luma(40%))[5], label-side: center),
    edge(<tm>, <tr>, res(luma(25%))[*0*], label-side: center, stroke: 1pt + luma(35%)),
    edge(<t8>, <ty>, res(luma(40%))[8], label-side: center), edge(<t9>, <ty>, res(luma(40%))[9], label-side: center),
    edge(<ty>, <tx>, res(luma(40%))[72], label-side: center), edge(<t4b>, <tx>, res(luma(40%))[4], label-side: center),
    edge(<tx>, <tr>, res(luma(40%))[288], label-side: center),
    edge(<tr>, <t0>, res(luma(25%))[*0*], label-side: center, stroke: 1pt + luma(35%)),
    node(enclose: (<tr>, <tm>, <tx>, <ty>, <t5a>, <t5b>, <t4b>, <t8>, <t9>),
      stroke: (paint: luma(55%), dash: "dashed", thickness: 0.6pt), fill: luma(97.5%), inset: 6pt, corner-radius: 6pt, name: <tbin>),
    node((7.6, 0.4), align(left, text(8.5pt, luma(30%))[#bin() a homemade 0: \ $5 - 5$ swallows \ the 4, 8 and 9]), stroke: none, name: <tnote>),
    edge(<tnote>, (6.55, 1.2), "-|>", bend: -25deg, stroke: 0.7pt + luma(45%)),
  ),
  caption: [The sheet's hand as one expression, $(4 + 6) + (5 - 5) times 4 times 8 times 9 = 10$. The cards sit at the bottom. Each circle combines the two values below it, and the numbers on the lines are the values passed up.],
) <fig-tree>

#definition(title: [groups])[
  A _group_ of the deal $(H, C)$ is a multiset of two or more cards that makes 10: a part of the hand, with or without one center card. Playing a group erases its hand cards; its center card, if any, stays. The hand is _cleared_ when it has been split into groups, reusing center cards as often as needed. A deal whose hand cannot be cleared is _stuck_. A deal is _dead_ if it has no group at all, so that not a single card can be erased.
]

Dead deals are stuck. @thm-single shows that the converse also holds: every stuck deal is dead. Intermediate values may be negative, as in $4 - 8$; every positive result also has an expression with nonnegative intermediates. Replace each subtree by an expression for its magnitude. At a sum or difference node the new value is either the sum of the two magnitudes or the larger minus the smaller. At a product node multiply them. The leaves stay the same.

*Assumptions.* The deck has four cards of each value from 0 to 10, or from 1 to 10 in @prop-oneten. A deck with a different mix changes the counts, and it changes the large-moduli step of @thm-five and the cases of @thm-big, but not the lemmas. Center cards may be reused by any number of groups, as the sheet says.

= Silent cards <sec-silent>

The proof of @prop-dead looked only at remainders mod 4. Here is the same idea for any modulus.

#mnote(inline: true)[On the four-hour clock, 4 and 8 land on 0.]Fix a modulus $m >= 2$, the number of hours on the clock of @fig-clock. A card is _silent_ if $m$ divides its value and _loud_ otherwise. Mod $m$, a silent card sits at 0, so it behaves like a zero.

#lemma(title: [one loud card])[
  Let $m >= 2$, and suppose that every element of $M$ is silent, that is, divisible by $m$, except possibly one element $x$. Then every value in $V(M)$ is congruent mod $m$ to $x$, to $-x$ or to 0.
] <lem-one>

#idea[proof by induction on trees][Every expression is built by joining two smaller expressions, down to single cards at the bottom, as in @fig-tree. To show that every value has some property, check it for single cards, then check that joining two pieces that have it gives a value that has it too. The property then climbs the tree from the bottom to the top, one join at a time. @fig-trees shows it climbing.]

#proof[
  We use induction on the expression tree. A leaf is either $x$ or silent. Consider an inner node whose branches have values $v_1$ and $v_2$. Each card is used once, so $x$ lies in at most one branch; say it is not in the second, so that $v_2 equiv 0$. The node's value is $v_1 + v_2$ or $v_1 - v_2$, both congruent to $v_1$; or $v_2 - v_1$, congruent to $-v_1$; or $v_1 v_2$, congruent to 0. By induction $v_1$ is congruent to $x$, $-x$ or 0, so the node's value is too.
]

#figure(
  alt: "Two expression trees on the cards 8, 3 and 4, mod 4. Left, (8 + 3) - 4 = 7: the loud 3 keeps the remainder 3 all the way up. Right, (8 + 3) x 4 = 44: the multiplication by 4 turns the remainder to 0.",
  diagram(
    spacing: (7mm, 8mm), edge-stroke: 0.7pt + luma(45%), mark-scale: 70%,
    node((1, -0.8), text(9pt)[$(8+3)-4 = 7 equiv 3$], stroke: none),
    op((1, 0), $-$, <a>), op((0, 1), $+$, <ap>), cardnode((2, 1), 4, <a4>),
    cardnode((-0.5, 2), 8, <a8>), cardnode((0.5, 2), 3, <a3>, loud: true),
    edge(<a8>, <ap>, res(luma(40%))[0], label-side: center),
    edge(<a3>, <ap>, res(redtext)[3], label-side: center, stroke: 1pt + red),
    edge(<ap>, <a>, res(redtext)[3], label-side: center, stroke: 1pt + red),
    edge(<a4>, <a>, res(luma(40%))[0], label-side: center),
    node((5, -0.8), text(9pt)[$(8+3) times 4 = 44 equiv 0$], stroke: none),
    op((5, 0), $times$, <b>), op((4, 1), $+$, <bp>), cardnode((6, 1), 4, <b4>),
    cardnode((3.5, 2), 8, <b8>), cardnode((4.5, 2), 3, <b3>, loud: true),
    edge(<b8>, <bp>, res(luma(40%))[0], label-side: center),
    edge(<b3>, <bp>, res(redtext)[3], label-side: center, stroke: 1pt + red),
    edge(<bp>, <b>, res(redtext)[3], label-side: center, stroke: 1pt + red),
    edge(<b4>, <b>, res(luma(40%))[0], label-side: center),
  ),
  caption: [@lem-one at work, mod 4. The loud 3 keeps its remainder as it rises through $+$ and $-$ (left), until a multiplication by a silent value wipes it out (right). It can never become 2, the remainder of 10.],
) <fig-trees>

With two loud cards there are a few more possibilities, but still not many. Below, $plus.minus$ is read “plus or minus”.

#block(breakable: false)[
For two numbers $x$ and $y$, write
#eqalt("S of x and y is the set of 0, plus or minus x, plus or minus y, plus or minus x plus or minus y, and plus or minus x times y.", $ S(x, y) = {0, plus.minus x, plus.minus y, plus.minus x plus.minus y, plus.minus x y}. $)
The set $S(x, y)$ contains the negative of each of its elements.

#lemma(title: [two loud cards])[
  Let $m >= 2$, and suppose that every element of $M$ is silent except possibly two elements $x$ and $y$. Then every value in $V(M)$ is congruent mod $m$ to an element of $S(x, y)$.
] <lem-two>
]

#proof[
  Again we use induction. Consider an inner node whose branches have values $v_1$ and $v_2$. If $x$ and $y$ lie in the same branch, say the first, then $v_1$ is congruent to an element of $S$ by induction and $v_2 equiv 0$. The node's value is then congruent to $0$, $v_1$ or $-v_1$, all in $S$ because $S$ is closed under negation. Otherwise each branch has at most one loud card, and @lem-one gives $v_1 equiv 0$ or $plus.minus x$, and $v_2 equiv 0$ or $plus.minus y$. Every sum, difference and product of these lies in $S$.
]

For example, mod 7 the cards 1 and 6 are worth $+1$ and $-1$, so $S(1, 6) = {0, plus.minus 1, plus.minus 2}$ mod 7. This set never includes 3, the remainder of 10 mod 7. Applying this to every possible group gives a test for dead deals.

#theorem(title: [congruence test])[
  Let $(H, C)$ be a deal and $m >= 2$. Suppose that at most one hand card is loud. Let $x$ be that card, or let $x = 0$ if every hand card is silent. If, for every center card $c$, no element of $S(x, c)$ is congruent to 10 mod $m$, then the deal is dead. In that case we say that the test _catches_ the deal at $m$.
] <thm-test>

#proof[
  A group consists of hand cards, among which only $x$ can be loud, and at most one center card $c$. If it has a center card, @lem-two shows that its value is congruent to an element of $S(x, c)$. If it has none, @lem-one shows that its value is congruent to 0 or $plus.minus x$, which also lie in $S(x, c)$. Either way the value is not congruent to 10, so it is not 10.
]

Which moduli need trying? Five suffice, and each of the five is needed.

#theorem(title: [five moduli suffice])[
  If the congruence test catches a deal at some modulus $m >= 2$, then it also catches the deal at one of $m = 3, 4, 6, 7, 9$. None of these five can be dropped, because each catches a deal that the other four miss.
] <thm-five>

#figure(
  alt: "A funnel from every modulus of at least 2 down to the five moduli 3, 4, 6, 7 and 9. Step one removes 2, 5 and 10, which divide 10. Step two removes 11 and above, where only 0 is silent. Step three removes 8, because 4 catches whatever 8 catches.",
  if phone { diagram(
    spacing: (0mm, 3mm), edge-stroke: 0.8pt, mark-scale: 70%,
    blob((0, 0), [every modulus $m >= 2$], width: 66mm, name: <p0>),
    blob((0, 2), [$3, 4, 6, 7, 8, 9, 11, 12, dots$], width: 66mm, name: <p1>),
    blob((0, 4), [$3, 4, 6, 7, 8, 9$], width: 66mm, name: <p2>),
    blob((0, 6), [*$3, 4, 6, 7, 9$* \ each one needed], tint: blue, width: 66mm, name: <p3>),
    ..range(3).map(k => (
      node((0, 2 * k + 1), box(width: 76mm, align(center, {
        set par(justify: false, leading: 0.35em)
        text(10pt, hyphenate: false, (
          [Remove *2, 5, 10*. They divide 10, so the target remainder 0 is always reachable.],
          [Remove *11 and above*. Only 0 is silent, so a seven-card hand has too many loud cards.],
          [Remove *8*. Every deal it catches is already caught by 4.],
        ).at(k))
      })), stroke: none, name: label("reason" + str(k))),
      edge(label("p" + str(k)), label("reason" + str(k)), "-"),
      edge(label("reason" + str(k)), label("p" + str(k + 1)), "-|>"),
    )).flatten(),
  ) } else { diagram(
    spacing: (10mm, 9mm), edge-stroke: 0.8pt, mark-scale: 70%,
    blob((0, 0), [every modulus $m >= 2$], width: 46mm, name: <s0>),
    blob((0, 1), [$3, 4, 6, 7, 8, 9, 11, 12, dots$], width: 46mm, name: <s1>),
    blob((0, 2), [$3, 4, 6, 7, 8, 9$], width: 46mm, name: <s2>),
    blob((0, 3), [*$3, 4, 6, 7, 9$* \ #text(8pt)[each one needed]], tint: blue, width: 46mm, name: <s3>),
    edge(<s0>, <s1>, "-|>"), edge(<s1>, <s2>, "-|>"), edge(<s2>, <s3>, "-|>"),
    ..range(3).map(k => (
      blob((1.6, k + 0.5), ([$2, 5, 10$], [$11, 12, dots$], [$8$]).at(k), width: 20mm),
      node((2.75, k + 0.5), box(width: 46mm, align(left, { set par(justify: false); text(8.5pt, hyphenate: false, (
        [divide 10, so $10 equiv 0$ is always reachable],
        [only 0 is silent, and a hand has $>= 3$ nonzero cards],
        [whatever it catches, 4 already catches]).at(k)) })), stroke: none),
      edge((0, k + 0.5), (1.6, k + 0.5), "-|>", stroke: luma(55%)),
    )).flatten(),
  ) },
  caption: if phone { [The proof of @thm-five. Read down the page. Each step removes some moduli until five are left.] }
    else { [The proof of @thm-five. Read down the left column: each box on the right removes some moduli, for the reason beside it, until five are left.] },
) <fig-funnel>

#proof[
  _Divisors of 10._ If $m$ divides 10, then 10 is congruent to 0, which always lies in $S$. The test never catches anything.

  _Moduli of 11 or more._ The only silent card is then 0, and the deck has only four 0s. A seven-card hand therefore has at least three loud cards, while the test allows at most one.

  _The modulus 8._ Here 10 is congruent to 2. Suppose that the test catches a deal at 8, and let $x$ be the loud card in the hand. We show that it also catches the deal at 4.
  - The set $S(x, c)$ contains $plus.minus x$ and $plus.minus c$ but nothing congruent to 2, while the cards 2, 6 and 10 are congruent to $plus.minus 2$ mod 8. So neither $x$ nor any center card is a 2, 6 or 10.
  - When $x$ and a center card $c$ are both odd, $x + c$ and $x - c$ are even and differ by $2c$, which is 2 mod 4. One of them is then 2 mod 4, that is, $plus.minus 2$ mod 8, and both lie in $S(x, c)$ with their negatives, so $S(x, c)$ contains 2 and the test does not catch the deal. In a deal that the test catches, therefore, $x$ and the center cards are not both odd.
  - Now work mod 4, where 10 is congruent to 2. Every hand card other than $x$ is 0 or 8, which is silent. If $x$ is odd, every center card is 0, 4 or 8, also silent, and $S(x, c)$ reduces to ${0, plus.minus x}$. If $x$ is even, it is 4 or absent, the whole hand is silent, and $S(0, c) = {0, plus.minus c}$ with $c$ not a 2, 6 or 10. Either way $S$ holds only 0 and odd remainders, never 2, so the test catches the deal at 4.

  #block(breakable: false)[That leaves 3, 4, 6, 7 and 9. Each catches a deal the other four miss, for the reason in the last column:
  #align(center, table(
    columns: (auto, auto, auto, 1fr), align: (center, left, left, left), inset: (x: 6pt, y: 2.5pt),
    table.header([$m$], [Hand], [Center], [Why the other four miss]),
    [3], [#ms(0,0,0,0,3,3,3)], [#ms(3,6,6,6)], [the three 3s are loud at 4, 6, 7, 9],
    [4], [#ms(0,0,0,0,1,4,4)], [#ms(4,4,8,8)], [1, 4, 4 are loud at 3, 6, 7, 9],
    [6], [#ms(0,0,0,0,6,6,6)], [#ms(1,1,1,1)], [at 3, a center 1 is already $equiv 10$; the 6s are loud at 4, 7, 9],
    [7], [#ms(0,0,0,0,1,7,7)], [#ms(1,1,1,6)], [1, 7, 7 are loud at 3, 4, 6, 9],
    [9], [#ms(0,0,0,0,2,9,9)], [#ms(2,2,2,7)], [at 3, $2 + 2 equiv 10$; 2, 9, 9 are loud at 4, 6, 7],
  ))]
  At its own modulus each hand has at most one loud card, and the test catches the deal.
]

Spelled out modulus by modulus, eight concrete shapes cover every deal the test catches. Some overlap, so the last row counts each deal once. In each shape the hand has no loud card or exactly one. Two more shapes add nothing. A hand of 0s and 6s with one 3 or 9 is caught at 6, and a hand of 0s and 9s with one 3 or 6 at 9, but only when every card on the table is a multiple of 3. The second row already has those deals. The shares are fractions of the #fmt(R.deals.stuck) stuck deals.

#figure(
  caption: [Eight shapes that cover every deal caught by the congruence test.],
  table(
    columns: (auto, auto, auto, auto, auto),
    align: (center, center, left, left, right),
    table.hline(stroke: 0.6pt),
    table.header([$m$], [10 mod $m$], [Hand], [Center cards], [Share]),
    table.hline(stroke: 0.4pt),
    [4], [2], [all in ${0, 4, 8}$], [no 2, 6 or 10], [#pct(variants.shape_deals.at("4-0"), R.deals.stuck)],
    [3], [1], [all in ${0, 3, 6, 9}$], [all in ${0, 3, 6, 9}$], [#pct(variants.shape_deals.at("3-0"), R.deals.stuck)],
    [4], [2], [${0, 4, 8}$ plus one odd card], [all in ${0, 4, 8}$], [#pct(variants.shape_deals.at("4-1"), R.deals.stuck)],
    [7], [3], [${0, 7}$ plus one of 1, 6, 8], [all in ${0, 1, 6, 7, 8}$], [#pct(variants.shape_deals.at("7-1"), R.deals.stuck)],
    [7], [3], [all in ${0, 7}$], [no 3, 4 or 10], [#pct(variants.shape_deals.at("7-0"), R.deals.stuck)],
    [9], [1], [all in ${0, 9}$], [no 1, 8 or 10], [#pct(variants.shape_deals.at("9-0"), R.deals.stuck)],
    [6], [4], [all in ${0, 6}$], [no 2, 4, 8 or 10], [#pct(variants.shape_deals.at("6-0"), R.deals.stuck)],
    [9], [1], [${0, 9}$ plus one of 2, 7], [all in ${0, 2, 7, 9}$], [#pct(variants.shape_deals.at("9-1"), R.deals.stuck)],
    table.hline(stroke: 0.4pt),
    [], [], [], [union], [#pct(R.deals.stuck - missed, R.deals.stuck)],
    table.hline(stroke: 0.6pt),
  ),
) <tab-shapes>

The mod 3 and mod 4 shapes will matter again, so they get names.

#definition(title: [the two families])[
  A multiset of cards is in the _3-family_ if every card is a multiple of 3, and in the _4-family_ if it has no 2, 6 or 10 and at most one odd card. Put another way, a multiset is in the 3-family if no card is loud mod 3, and in the 4-family if at most one card is loud mod 4 and no card is congruent to 2 mod 4.
] <def-families>

#figure(
  alt: "Two rows of the card values 0 to 10. The 3-family allows any number of 0, 3, 6 and 9, and nothing else. The 4-family allows any number of 0, 4 and 8, at most one card in all from 1, 3, 5, 7 and 9, and none of 2, 6 and 10.",
  familypic,
  caption: [The card values each family allows. A multiset may hold any number of the solid values, at most one card in all from the dashed values, and none of the faded, struck-through ones. Neither row can make 10.],
) <fig-families>

Taking cards away keeps a multiset in its family, and so does adding a 0. Nonzero cards in both families could only be 3s and 9s, with at most one odd card among them, so two or more nonzero cards are never in both families. No multiset in either family makes 10, by @lem-one: mod 3 every value is 0, and mod 4 every value is 0 or odd, while 10 is 1 mod 3 and 2 mod 4.

*Why one loud card is so weak.* Because each card is used once, an expression is _affine_ in each card, which means that its value has the form $A x + B$, where $A$ and $B$ are built from the other cards. Computer scientists call such expressions #link("https://www.sciencedirect.com/science/article/pii/S0304397517307478")[read-once formulas]. If every other card is silent, then $B equiv 0$, and $A$ is $plus.minus 1$ if nothing multiplied $x$, or congruent to 0 if something did. So the value is congruent to $plus.minus x$ or 0. This gives a second proof of @lem-one.

= Four cards face down <sec-waste>

#tryit[In the arithmetic-group variant, allow $+$, $times$ and brackets. I deal you seven cards. You turn over a 2, an 8 and a 0. Would you like to see the other four? Can you use all seven cards exactly once to make 10 without looking?]

Call the four hidden cards $a$, $b$, $c$ and $d$. Whatever they are,
$ 2 + 8 + 0 times (a + b + c + d) = 10. $
The zero gives us a _wastebasket_. Every card in the hand appears once. We haven't touched the center.

Play the same hand with pairs alone. Turn over four threes. The center holds four sixes. Erase the 2 and the 8. Where will you find a 7 for even one of those threes? The zero needs a 10, too. All five cards stay.

With multiplication back in play, why would a hand with a zero ever get stuck? Every stuck deal the congruence test misses (#pct(missed, R.deals.stuck) of all stuck deals) has at least two zeros in the hand. A typical one has hand $#ms(0,0,0,0,6,7,7)$ and center cards drawn from 1, 5, 6, 7, 8, with at least one 5.

#tryit[Using some of the cards 1, 6, 7 and 7, each at most once, and $+$, $-$ and $times$, get as close to 10 as you can.]

#figure(
  alt: "The wastebasket as a tree: a plus joins E, cards that make 10, with P times 0, where P is every other card. The product is 0, so P is thrown away.",
  diagram(
    spacing: (7mm, 9mm), edge-stroke: 0.8pt, mark-scale: 70%,
    op((1, 0), $+$, <r>),
    blob((0, 1), [$E$ \ #text(8pt)[makes 10]], tint: green, name: <e>),
    op((2, 1), $times$, <m>),
    blob((1.6, 2), [$P$ \ #text(8pt)[every other card]], tint: luma(45%), name: <p>),
    cardnode((2.5, 2), 0, <z>),
    edge(<e>, <r>, res(greentext)[10], label-side: center),
    edge(<m>, <r>, res(luma(40%))[0], label-side: center),
    edge(<p>, <m>), edge(<z>, <m>),
    node(enclose: (<m>, <p>, <z>), stroke: (paint: luma(55%), dash: "dashed", thickness: 0.6pt),
      fill: luma(97%), inset: 7pt, corner-radius: 6pt),
    node((3.35, 1.5), text(8.5pt, luma(35%))[#bin(size: 14pt) \ the \ wastebasket], stroke: none, name: <wnote>),
  ),
  caption: [The wastebasket: @fig-tree with letters in place of cards. If some cards make 10, put every other card into $P$; multiplying by the 0 throws them away.],
) <fig-waste>

For example, the hand ${0, 2, 3, 5, 7, 8, 9}$ contains $3 + 7$, so the whole hand makes 10: $(3 + 7) + (2 times 5 times 8 times 9) times 0$. The next lemma says exactly what a multiset with a 0 can make.

#lemma(title: [wastebasket])[
  Let $M$ contain at least one 0, and let $N$ be its nonzero elements. Then $M$ can make 0, and apart from that it can make exactly the values that some part $N'$ of $N$ can make, together with their negatives:
  #eqalt("V of M is 0 together with plus or minus V of N prime, over every part N prime of N.", $ V(M) = {0} union union.big_(N' "a part of" N) plus.minus V(N'). $)
] <lem-waste>

#proof[
  _Every listed value can be made._ Take an expression $E$ over $N'$. The rest of $M$ contains a 0. If the rest is only that 0, use $E + 0$ and $0 - E$. Otherwise let $P$ be any expression over the rest with one 0 removed, and use $E + P times 0$ and $P times 0 - E$. To get 0 itself, multiply anything by the 0.

  _Nothing else can be made._ We show by induction that every subexpression has value 0, or $plus.minus w$ where $w$ can be made by some part of the subexpression's nonzero cards. A leaf is 0 or a nonzero card, which is a part by itself. At a node, combining 0 with a value $w$ gives 0 or $plus.minus w$. Combining $plus.minus u$ and $plus.minus w$, where $u$ comes from a part $N'_1$ of the first branch and $w$ from a part $N'_2$ of the second, gives $plus.minus (u + w)$, $plus.minus (u - w)$ or $plus.minus u w$. Each of these is $plus.minus$ a value of the part made of $N'_1$ and $N'_2$ together.
]

The wastebasket can hand back $-E$ as well as $E$. The sign does no harm, because whenever a set of cards can make $-10$, it can also make $10$.

#lemma(title: [negatives flip])[
  If $M$ consists of nonnegative numbers and $v in V(M)$ is negative, then $-v in V(M)$.
] <lem-flip>

#proof[
  We use induction on the expression; a leaf is never negative. At a node whose branches have values $v_1$ and $v_2$, there are three cases. If $v = v_1 - v_2$, then $-v = v_2 - v_1$. If $v = v_1 + v_2 < 0$, one of them, say $v_1$, is negative; by induction $-v_1$ can be made from the same cards, and $-v = (-v_1) - v_2$. If $v = v_1 v_2 < 0$, exactly one factor is negative, say $v_1$, and $-v = (-v_1) v_2$.
]

#idea[if and only if][“A if and only if B” means that A and B are true together or false together: each one guarantees the other. “A exactly when B” says the same thing. So the next theorem is a complete test. It says when a deal with a 0 is dead, and also when it is not.]

#theorem(title: [hands with a zero])[
  Suppose that the hand contains a 0, and let $N$ be its nonzero cards.
  + The deal is dead if and only if no part of $N$, with or without one center card, makes 10, and no center card is a 10.
  + If the deal is not dead, the whole hand, with at most one center card, makes 10. So a single group erases all seven cards.
] <thm-zero>

#proof[
  Suppose that some part of $N$, perhaps with a center card $c$, makes 10, or that a center card $c$ is a 10 on its own. Take a 0 from the hand, multiply every unused hand card by it, and add the result to that 10. If no card is unused, add the 0 itself. The whole hand, together with $c$ if it was used, now makes 10, so it is a group. This argument proves (2) and shows that such a deal is not dead.

  Conversely, suppose that the deal has a group. If the group contains no 0, its hand cards form a part of $N$ that makes 10 with the group's center card, if any. If it contains a 0, @lem-waste gives a part of its nonzero cards that makes 10 or $-10$, and @lem-flip turns $-10$ into 10. That part is a part of $N$ with at most one center card, or else a center card alone, which must then be a 10.
]

About half of all hands (#pct(hand-facts.zero, hand-facts.total)) contain a 0, and they account for #pct(variants.zero_hand, R.deals.stuck) of stuck deals. For them, the question "can this deal be cleared?" is the puzzle "can some of these cards make 10?" on a handful of numbers. In the deals the congruence test misses, the hand turns out to have at least two 0s, so at most six cards are ever in play; @app-lists lists all #variants.missed.len() such hands. Take the typical hand $#ms(0,0,0,0,6,7,7)$ with center 1: no part of ${1, 6, 7, 7}$ makes 10. (All four cards together appear as 1677 on the list of impossible Make 10 puzzles in the Japanese Wikipedia article on that game; see the Sources.)


The proof for the hand with three 1s and four 0s borrows a classic argument.

#tryit[With the cards 1, 1, 1 and 3, each used at most once, and $+$, $-$ and $times$, what is the biggest number you can make?]

#lemma(title: [subtraction never helps you reach far])[
  Take an expression whose leaves are nonnegative, let $v$ be its value, and let $v^+$ be the value of the same expression with every $-$ replaced by $+$. Then $|v| <= v^+$.
] <lem-size>

#proof[
  We use induction on the expression. At a leaf, $|v| = v = v^+$. At a node whose branches have values $a$ and $b$, induction gives $|a| <= a^+$ and $|b| <= b^+$, so
  #eqalt("The size of a plus or minus b is at most the size of a plus the size of b, which is at most a-plus plus b-plus; and the size of a times b is the size of a times the size of b, which is at most a-plus times b-plus.", $ |a plus.minus b| <= |a| + |b| <= a^+ + b^+ quad "and" quad |a b| = |a| |b| <= a^+ b^+. $)
  The right-hand sides are the node's value with every $-$ replaced by $+$.
]

#proposition(title: [three ones])[
  The hand $#ms(0,0,0,0,1,1,1)$ is dead whenever every center card is 1, 2 or 3.
] <prop-ones>

#proof[
  The center card $c$ is not a 10, so by @thm-zero it is enough to show that no part of ${1, 1, 1, c}$ makes 10. Take an expression over such a part and replace $c$ by $1 + dots.c + 1$, with $c$ ones. The value is unchanged, and the expression now uses at most six 1s. By @lem-size, the absolute value of its value is at most what the same expression gives with every $-$ replaced by $+$, which leaves only $+$ and $times$. So it is enough to know that six 1s, combined with $+$ and $times$, reach at most $(1+1+1) times (1+1+1) = 9$. This bound is a small case of a result of Selfridge, reported by Guy (1986): with $+$ and $times$, $k$ ones make at most $3^(k\/3)$.
]

= Reducing large hands to seven cards <sec-big>

Without a zero card, unused cards are harder to absorb. Two equal cards make a homemade 0, $x - x$. Two cards that differ by 1 make a homemade 1, which multiplies an expression without changing it. In the sheet’s example, $5 - 5$ absorbs the three cards left after $4 + 6$:

#eqalt("(4 plus 6) plus (5 minus 5) times 4 times 8 times 9 equals 10.", $ (4 + 6) + (5 - 5) times 4 times 8 times 9 = 10. $)

*Every hand has a homemade 0 or a homemade 1.* Sort the eleven card values into six boxes: 0 and 1, 2 and 3, 4 and 5, 6 and 7, 8 and 9, and 10 alone. Seven cards cannot all go into different boxes, so some box holds two of your cards. Those two are equal, which gives a homemade 0, or they differ by 1, which gives a homemade 1. By exact count, #share(hand-facts.equal, hand-facts.total, digits: 0) of hands hold two equal cards and #share(hand-facts.consecutive, hand-facts.total, digits: 0) hold two cards that differ by 1. These tricks let us keep a 10 we already have. They give no guarantee of finding one. The hand of @prop-dead is full of equal cards and still stuck.

#figure(
  alt: "Six boxes labeled 0 or 1, 2 or 3, 4 or 5, 6 or 7, 8 or 9, and 10, holding the cards 1 to 7: the 1 alone, then 2 and 3, 4 and 5, and 6 and 7 in pairs; the last two boxes are empty.",
  pigeon((1, 2, 3, 4, 5, 6, 7)),
  caption: [Seven cards, six boxes: some box must hold two cards. Look at any box with two cards in it. They are equal or differ by 1, so they make a homemade 0 or a homemade 1; here $3 - 2 = 1$.],
) <fig-boxes>

Even a hand with no repeated card manages.

#tryit[Make 10 from 1, 2, 3, 4, 5, 6 and 7, using every card exactly once, with $+$, $-$ and $times$.]

At seven cards, the two families and one exceptional hand account for every failure to make 10 with all the cards. The proof settles that size by cases (@app-seven), then reduces every larger hand to it. The induction reaches the entire forty-card nonzero deck.

#idea[certificates][Finding an expression that makes 10 can take a long search, but checking one takes a minute with pencil and paper. A _certificate_ is such a checkable answer, written down. Our proof does not need them, but a search that knows nothing about the proof found #fmt(R.certificates.cases) of them, covering seven and eight cards. You can check any one by hand, and a short, separate program checks them all.]

#theorem(title: [big hands])[
  Let $M$ be a multiset of seven to forty nonzero cards, with at most four of each value, that is in neither family. Then $M$ makes 10, using every one of its cards, with exactly one exception, $M = #ms(1,6,6,7,7,7,7)$. That multiset has a part that makes 10, namely $1 + 7 + 7 + 7 - 6 - 6$, but all seven cards together cannot.
] <thm-big>

#proof(title: [Proof by induction])[@app-seven proves the case of seven cards. The argument after this proof shows that the exception cannot use all seven. A program follows the appendix on all #fmt(R.certificates.by_size.at("7")) eligible seven-card multisets, and a separate search found its own expressions for the same hands and for eight cards.

For example, start with $1,2,3,4,5,6,7,8$. Reserve 1 and 2. Replace the free 3 and 4 by $4-3=1$, leaving $1,1,2,5,6,7,8$. Any expression for these seven cards expands to one for the original eight when we put $4-3$ back. The reservations keep the smaller hand out of the two forbidden families.

Take eight or more cards. Reserve one not divisible by 3. Also reserve one of 2, 6 or 10 if present, otherwise two odd cards. At most three cards are reserved. Keeping them protects us from both modular families.

At least five cards remain free. Since each value occurs at most four times, at least two different values are free. Let $a<b$ be the two smallest distinct free values. Replace one of each by $d=b-a$. The new card lies between 1 and 9. The hand gets one card smaller while keeping its reserved cards.

Could this create a fifth copy of $d$? Then four copies were already present, and at least one was free. Since $d<b$, the choice of $a,b$ forces $d=a$. But we removed an $a$, so adding $d$ restores the count to four.

One repair suffices if the smaller hand is the seven-card exception. The original then had at least three 7s. It also had a 6, so the reservations include at most one 7. Take a free 7 and a different free value instead. Their difference is at most 6, and removing the 7 leaves at most three. Thus the exception is avoided. This repair cannot create a fifth copy of another value. If the original had four equal cards, at least three of them survived the first replacement. In the exception only 7 occurs that often.

By induction the smaller hand makes 10 using every card. Replace the occurrence of the new card by its difference $b-a$. The resulting expression uses each original card once.]


#mnote(inline: true)[One exceptional seven-card hand.]*Why does the extra seven hurt?* The enumeration gives every whole number from 0 to 20 _except_ 10. We can explain the hole by hand. Suppose the seven cards make 10. In that expression replace every 7 by 0 and both 6s by $-1$. This preserves the remainder modulo 7. Only three inputs survive, each of magnitude 1.

A branch with $k$ surviving inputs has magnitude at most $k$. Addition and subtraction respect that bound. Multiplying branches with $a$ and $b$ survivors gives magnitude at most $a b$, strictly less than $a+b$ whenever $1 <= a+b <= 3$. No later operation can make up that loss.

Only $+3$ between $-3$ and $+3$ has the right remainder. All three inputs must therefore contribute $+1$, with no multiplication above any of them. Restore the original numbers. Their signs force $1-6-6=-11$. The four sevens now owe us 21.

Without multiplication, four signed sevens give an even multiple of 7. With multiplication, every product uses only sevens and so is divisible by 49. At most two sevens remain outside products. Their signed sum can give only $0, plus.minus 7$ or $plus.minus 14$ modulo 49. None gives 21. This proves the exception.

*Why seven?* Call a multiset _ten-free_ if no part of it with two or more cards makes 10. @fig-seven counts the nonzero ten-free multisets that are in neither family.

#figure(
  alt: "A bar chart of the ten-free multisets of nonzero cards outside both families, by number of cards. For 1 to 7 cards the counts are " + R.ten_free.by_size.map(str).join(", ", last: " and ") + ": at seven cards none is left.",
  placement: auto,
  lqd(width: 8cm, height: 3.6cm,
    xlabel: [nonzero cards], ylabel: [ten-free multisets],
    xaxis: (ticks: range(1, 8)), ylim: (0, 80),
    lq.bar(range(1, 8), R.ten_free.by_size, fill: luma(82%), stroke: luma(40%)),  // report.py ten_free
    lq.place(7, 5, text(8pt)[*0*]),
  ),
  caption: [How many ten-free multisets of nonzero cards lie outside both families, by number of cards. Look at the last bar: at seven cards none is left. Exhaustive count.],
) <fig-seven>

Nine of the ten survivors at six cards (listed in @app-lists) rest on four silent 7s or four silent 9s. Four 7s with two cards from 1, 6, 8, all worth $plus.minus 1$ mod 7, reach only $0, plus.minus 1, plus.minus 2$ and never 3 (@lem-two). Four 9s with two cards from 2 and 7, worth $plus.minus 2$ mod 9, never reach 1. The deck has no fifth 7 or 9, so a seventh card would be a third loud card, and @lem-two no longer applies. The tenth survivor, three 6s with three 7s, has no such explanation. Mod 7 the 6s are three loud cards, and $7 - 6 - 6 - 6 = -11$ does land on 3. It was checked directly. At seven cards nothing survives, and seven is exactly the number of cards Erase deals. That follows from @thm-big: such a hand makes 10 with all its cards, and the exception does it with six. Looking only for a smaller ten-making part misses at least one hand. In ${6, 6, 6, 7, 7, 7, 7}$ the only part that makes 10 is all seven cards, $7 + 7 + 7 + 7 - 6 - 6 - 6$.

Now we can draw the consequences.

#mnote[All or nothing!]
#theorem(title: [single group])[
  In every deal, either no card can be erased, or the whole hand, together with at most one center card, makes 10.
] <thm-single>

#proof(title: [Proof, using @thm-big])[
  If the hand has a 0, this is @thm-zero. Otherwise the hand is seven nonzero cards.

  _The hand is in neither family._ If it is not the exception, @thm-big says that the whole hand makes 10. If it is the exception $#ms(1,6,6,7,7,7,7)$, add any center card $c$. If $c$ is 0, the wastebasket turns $1 + 7 + 7 + 7 - 6 - 6$ into an expression over all eight cards. If $c$ is not 0, the eight cards contain a 1 and a 6, so they are in neither family, and @thm-big applies.

  _The hand is in a family._ Take a group, if the deal has one. A group makes 10 and a multiset in a family never does, so the group is in neither family. Its hand cards are in the hand's family, because taking cards away keeps a multiset in its family. So the group has a center card $c$, and $c$ is not 0, because adding a 0 also keeps a multiset in its family. Now look at the hand together with $c$, eight nonzero cards. They contain the group, so they are not in the hand's family. Seven nonzero cards are never in both families, so the hand is not in the other family, and neither are the eight cards. By @thm-big the eight cards make 10, and they form a single group that clears the hand.
]

For example, $#ms(3,3,3,3,6,6,6)$ is in the 3-family, so it needs help. With a center 1, the eight cards give $(3 times 3 + 1) + (6 - 6) times 3 times 3 times 6 = 10$.

#theorem(title: [classification])[
  A deal is stuck if and only if it is dead. A deal is dead exactly when one of the following holds:
  - the hand contains a 0, no part of its nonzero cards makes 10 with or without one center card, and no center card is a 10; or
  - the hand contains no 0, and for every center card $c$, the hand together with $c$ is in the 3-family or the 4-family.
] <thm-class>

#proof(title: [Proof, using @thm-big])[
  A dead deal is stuck, and by @thm-single a stuck deal is dead. The first bullet is @thm-zero. Now take a hand with no 0.

  If the hand together with each center card is in a family, then so is every group, since a group is a part of one of these multisets. Family multisets never make 10, so the deal is dead.

  Conversely, suppose that the deal is dead. @thm-big says that seven to forty nonzero cards make 10 unless they are in a family or are the exception. In a dead deal the hand does not make 10, and neither does the hand together with a center card, since each would be a group. The hand is not the exception either, because part of the exception makes 10 and would be a group. So the hand is in a family. With a center card $c$ that is not 0, the hand and $c$ are eight nonzero cards that do not make 10, and eight cards are not the exception, so they are in a family too. A center 0 keeps the hand in its family.
]

The second bullet is the congruence test at $m = 3$ or $m = 4$, written out: the first three rows of @tab-shapes. The first bullet covers #fmt(variants.zero_hand) deals and the second #fmt(no-zero-hand). @fig-status shows how they split.

#figure(
  alt: "Of the " + fmt(R.deals.stuck) + " stuck deals, " + fmt(variants.zero_hand) + " have a zero in the hand. The congruence test catches " + fmt(variants.caught_zero) + " of these. The other " + fmt(missed) + " have too little material. All " + fmt(no-zero-hand) + " stuck deals without a zero in the hand are caught at modulus 3 or 4.",
  if phone {
    set align(left)
    set text(size: 11.5pt)
    set par(leading: 0.5em, spacing: 0.5em)
    block(width: 100%, inset: 7pt, stroke: 0.7pt + slate, radius: 3pt)[
      *#fmt(R.deals.stuck) stuck deals*
    ]
    block(width: 100%, above: 7pt, inset: 7pt, stroke: 0.7pt + blue, radius: 3pt)[
      *Hand has a 0* \ #fmt(variants.zero_hand) deals (#pct(variants.zero_hand, R.deals.stuck))

      Hand proof in @thm-zero.

      #block(inset: (left: 10pt), stroke: (left: 1pt + blue))[
        *#fmt(variants.caught_zero)* caught by the congruence test.

        *#fmt(missed)* missed by the test. Small Make 10 checks find too little material.
      ]
    ]
    block(width: 100%, above: 7pt, inset: 7pt, stroke: (paint: purple, thickness: 0.7pt, dash: "dashed"), radius: 3pt)[
      *No 0 in hand* \ #fmt(no-zero-hand) deals (#pct(no-zero-hand, R.deals.stuck))

      Caught at modulus 3 or 4. Uses @thm-big.
    ]
  } else { diagram(
    spacing: (5mm, 10mm), edge-stroke: 0.8pt, mark-scale: 70%,
    blob((1, 0), [*#fmt(R.deals.stuck)* stuck deals], name: <all>),
    blob((0.5, 1), [hand has a 0: *#fmt(variants.zero_hand)* (#pct(variants.zero_hand, R.deals.stuck)) \ #text(8.5pt)[exactly characterized by @thm-zero]], tint: green, width: 54mm, name: <z>),
    blob((1.85, 1), [no 0 in hand: *#fmt(no-zero-hand)* (#pct(no-zero-hand, R.deals.stuck)) \ #text(8.5pt)[exactly the test at $m = 3, 4$]], tint: purple, dashed: true, width: 46mm, name: <nz>),
    blob((0, 2), [also caught by the \ congruence test: *#fmt(variants.caught_zero)*], tint: green, width: 40mm, name: <zt>),
    blob((1, 2), [too little material: *#fmt(missed)* \ #text(8.5pt)[small Make 10 checks]], tint: green, width: 40mm, name: <zl>),
    edge(<all>, <z>, "-|>", stroke: green), edge(<all>, <nz>, "-|>", stroke: purple),
    edge(<z>, <zt>, "-|>", stroke: green), edge(<z>, <zl>, "-|>", stroke: green),
  ) },
  caption: if phone { [Where the stuck deals live. The indented counts split the hands with a 0. The dashed box also uses @thm-big.] } else { [Where the stuck deals live. The purple box with a dashed border uses @thm-big; the green boxes do not.] },
) <fig-status>

*Cards 1 to 10.* Suppose you play with cards 1 to 10, four of each: 40 cards, or playing cards with aces as 1 and the queens, which stand for 0, left out. How much of the argument needs a 0? Only @sec-waste, where a real 0 throws cards away. The silent cards of @sec-silent and the big hands of @sec-big do not: @thm-big is about nonzero cards, and most of its expressions make their own 0s and 1s from pairs such as $7 - 7$ and $9 - 8$. So with no 0 in the deck the wastebasket section drops out, every deal that is not stuck still clears in a single group (@thm-single), and only the two families can block a deal.

#mnote[No 0 in the deck? Then watch for 4s and 8s, or 3s, 6s and 9s.]
#proposition(title: [cards 1 to 10])[
  With four cards of each value from 1 to 10, and $+$, $-$ and $times$, a deal is stuck exactly when
  + all eleven cards, hand and center, are 3s, 6s and 9s; or
  + the hand is seven of the eight 4s and 8s, and every center card is odd or is the last 4 or 8.
  There are #fmt(R.no_zero.stuck) such deals among the #fmt(R.no_zero.total), about 1 in #million(R.no_zero.one_in).
] <prop-oneten>

#proof(title: [Proof, using @thm-big])[
  The hand has no 0, so by @thm-class the deal is stuck exactly when, for every center card $c$, the hand together with $c$ is in the 3-family or the 4-family. Taking $c$ away keeps a multiset in its family, and seven nonzero cards are never in both families, so the hand is in one family and every center card keeps it there. In the 3-family every card is a 3, 6 or 9. There are twelve of these, so the hand takes seven of them and the center four of the other five: $binom(12, 7) binom(5, 4) = "3,960"$ deals. In the 4-family the nonzero cards are 4s and 8s, plus at most one odd card. If the hand had an odd card, every center card would have to be a 4 or an 8, and only two would be left. So the hand is seven of the eight 4s and 8s, in $binom(8, 7) = 8$ ways, and each center card is one of the 20 odd cards or the last 4 or 8, in $binom(21, 4) = "5,985"$ ways. The count is $8 times "5,985" = "47,880"$ deals, and $"3,960" + "47,880" = "51,840"$ out of $binom(40, 7) binom(33, 4) = "762,894,475,200"$. The brute-force counter, which uses none of the theorems, finds the same #fmt(R.no_zero.stuck).
]

The deal of @prop-dead is of the second kind.

*Smaller hands behave differently.* With fewer cards a hand can get _partly stuck_, which means that some cards can be erased, but not all. Take the three cards 2, 2, 5 with four 7s in the center. Every group leaves a card: $2 times 5$ strands a 2, and $(7 - 2) times 2$ strands the 5. Keeping four center cards and shrinking the hand, partly stuck deals become rarer with every card, and at seven they are gone, the same size at which @fig-seven reaches zero.

#figure(
  caption: [Hand size against stuck deals, with four center cards throughout. Exhaustive at every size.],
  table(
    columns: (auto, auto, auto),
    align: (center, right, right),
    table.hline(stroke: 0.6pt),
    table.header([Hand size], [Stuck deals], [Of those, partly stuck]),
    table.hline(stroke: 0.4pt),
    ..variants.sizes.map(x => (str(x.size), [1 in #fmt(int(calc.round(x.total / x.stuck)))],
      if x.partial == 0 { [none] } else { share(x.partial, x.stuck, digits: 3) })).flatten(),
    table.hline(stroke: 0.6pt),
  ),
) <tab-sizes>

*A closed form.* If a group may borrow any number of center cards, the hand and the center play the same role, and the answer depends only on the eleven cards on the table. The count then has a short formula.

#theorem(title: [any number of center cards])[
  If groups may use any number of center cards, a deal is stuck exactly when its eleven cards, hand and center together, are in the 3-family or in the 4-family.
] <thm-any>

#proof(title: [Proof, using @thm-big])[
  If the eleven cards are in a family, so is every group, and no group makes 10. Otherwise there are two cases. If no card is 0, the eleven cards make 10 together by @thm-big, and the whole table is one group. If some card is 0, there are at least seven nonzero cards, because the deck has only four 0s, and they are in neither family. So they include a card that is not a multiple of 3, and either a 2, 6 or 10 or two odd cards. Choose seven nonzero cards that include these, so that the seven are in neither family. By @thm-big some part of the seven makes 10, and the wastebasket absorbs every other card on the table.
]

Counting the eleven-card sets in each family: the 3-family draws from the sixteen 0s, 3s, 6s and 9s; the 4-family takes all eleven cards from the twelve 0s, 4s and 8s, or ten of them plus one of the twenty odd cards. No eleven cards are in both families, since they would be 0s with at most one 3 or 9, and there are only four 0s. So

#eqalt("The chance of a stuck deal is 16 choose 11, plus 12 choose 11, plus 20 times 12 choose 10, all over 44 choose 11. That is 5,700 over 7,669,339,132, about 1 in 1,345,498.", $ P("stuck") = (binom(16, 11) + binom(12, 11) + 20 binom(12, 10)) / binom(44, 11) = 5700 / "7,669,339,132" approx 1 / "1,345,498". $)

= The other readings <sec-other>

*Plus and minus only.* Without $times$, the modulus 2, useless above, does most of the work.

#proposition(title: [parity])[
  With only $+$ and $-$, if the hand holds an odd number of odd cards and no center card is odd, at least one card is left.
] <prop-parity>

#proof[
  Subtracting a number changes parity exactly as adding it does, so a group's value has the same parity as the sum of its cards. Ten is even, so every group holds an even number of odd cards. Without an odd center card, the odd cards in the hand, an odd number of them, cannot all be covered.
]

#idea[count the odd cards][With only $+$ and $-$, odd cards can only leave in twos: odd and odd make even, and 10 is even. So count your odd cards. If the number is odd and no center card is odd, one of them is staying.]

The deck has 20 odd and 24 even cards. Choose $k$ odd cards and $7 - k$ even cards for the hand, then all four center cards from the $17 + k$ even cards that remain. Adding up over the odd values of $k$, the obstruction occurs in

#eqalt("The sum over odd k of 20 choose k, times 24 choose 7 minus k, times 17 plus k choose 4, divided by 44 choose 7 times 37 choose 4, equals " + fmt(PM.zero.parity) + " over " + fmt(R.deals.total) + ", about " + dp(PM.zero.parity_percent, 3) + " percent.", $ (sum_(k "odd") binom(20, k) binom(24, 7-k) binom(17+k, 4)) / (binom(44, 7) binom(37, 4)) = #fmt(PM.zero.parity) / #fmt(R.deals.total) approx #dp(PM.zero.parity_percent, 3)% $)

of deals. Counting all hand partitions gives #fmt(play.zero.plus_minus) stuck deals with $+$ and $-$, or #share(play.zero.plus_minus, play.zero.total, digits: 3).

#mnote(inline: true)[Find each card a partner. A card with no partner stays.]*Pairs only, as printed.* Here the answer is a matter of counting.

#proposition(title: [pairs only])[
  Under the printed rules, pair off the hand as far as possible: each card $a$ with a card $10 - a$, and 5s with each other. The hand can be cleared exactly when every card left over has its complement in the center. Concretely, for each value $a$ from 0 to 4: if the hand has more $a$'s than $(10 - a)$'s, the center must contain a $10 - a$, and if it has fewer, the center must contain an $a$. If the hand has an odd number of 5s, the center must contain a 5.
] <prop-pairs>

#proof[
  A card $a$ can be erased only together with a card worth $10 - a$, from the hand or from the center. Within the hand, $a$'s and $(10 - a)$'s pair off until one kind runs out, and 5s pair with each other. Each card left over can only be erased by a center card, which is reusable, so one center card of the right value is both necessary and enough.
]

Counting the hands that meet this condition, value by value (add the cases, then subtract what was counted twice), shows that a deal can be cleared in #fmt(R.pairs.zero.total - R.pairs.zero.stuck) of the #fmt(R.deals.total) deals, about #dp(100 * (R.pairs.zero.total - R.pairs.zero.stuck) / R.pairs.zero.total, 3)%. The counting program #box[`count.py --pairs`] applies the rule of @prop-pairs to every value pattern, and the tests compare the rule with a brute-force search on random deals.

*Addition only.* The hand must split into piles that each sum to 10, with at most one center card per pile. Finding such a split is a small packing problem. One obstruction is quick to see. A 10 can only be erased together with 0s, since every other card would push the sum past 10. The counting program #box[`count.py --addition`] tries every split of each hand into piles, notes which center values the piles need, and counts every deal: #dp(100 - R.addition.zero.percent, 2)% of deals pack perfectly, and #dp(100 - R.addition.no_zero.percent, 2)% with cards 1 to 10 (@tab-readings). A simulation of #fmt(S.zero.deals) deals (seed 1) agrees, with #pct(S.zero.addition, S.zero.deals) $plus.minus$ #pm(S.zero.addition, S.zero.deals) stuck.

*With division.* Intermediate fractions are allowed and the divisor must be nonzero. The four cards 1 1 9 9 make $(1 + 1 div 9) times 9 = 10$. Start from the #fmt(variants.dead_patterns) value patterns already stuck without division. The exact rational search leaves #fmt(division.fraction.first()) physical deals in #division.patterns patterns. Of those patterns #division.four_zeros have four zeros in the hand. Running the search with integer division gives the same count. On the deck without zeros division clears every deal.

*With unrestricted center cards.* By @thm-any only the two families need a construction. In the 4-family the eleven cards include at least two zeros, two 4s and two 8s. Make $8+8 div 4$ and absorb the leftovers with a zero. In the 3-family with a zero there are at least seven nonzero cards. A 9 leaves an equal pair among the others: use $9+x div x$. Without a 9 there are at least three 3s and three 6s: use $3 times 3+6 div 6$. In the 3-family without a zero there are at least three each of 3, 6 and 9. Make $9+9 div 9$, then make zero from two spare 3s. A zero absorbs all unused cards in each case. These expressions use only exact integer divisions.

*Wild cards.* The sheet's second variation puts "wildcards" in the deck, and the teacher page suggests a king, a card the 0 to 10 deck does not otherwise use. Take the 44 cards plus the four kings as wild cards. We let a wild card be worth any value from 0 to 10, chosen by the player each time it is used.

#proposition(title: [wild cards])[
  With $+$, $-$ and $times$ and four wild kings in the deck, every deal with a wild card in it can be cleared in a single group. So a deal is stuck exactly when it has no wild card and is stuck in the ordinary game. The stuck deals number #fmt(R.wild.stuck) of the #fmt(R.wild.total), about 1 in #fmt(R.wild.one_in).
] <prop-wild>

#proof[
  Pick a wild card $w$ in the deal, and give every other wild card in the hand the value 0. Sort the hand cards other than $w$ as $a_1 <= a_2 <= dots.c <= a_k$, and take their alternating sum from the top, $t = a_k - a_(k-1) + a_(k-2) - dots.c$. Grouping the terms in pairs from the top, $(a_k - a_(k-1)) + (a_(k-2) - a_(k-3)) + dots.c$, shows that $t >= 0$. Grouping them after the first term, $a_k - (a_(k-1) - a_(k-2)) - dots.c$, shows that $t <= a_k <= 10$. Give $w$ the value $10 - t$. Then these cards and $w$ make 10, using only $+$ and $-$. If $w$ is in the hand, they are the whole hand; if $w$ is in the center, they are the whole hand and one center card. Either way a single group erases all seven cards. Deals with no wild card are exactly the deals of the ordinary game, so they contribute the same #fmt(R.deals.stuck) stuck deals, now out of $binom(48, 7) binom(41, 4)$.
]

Each wild card takes a single value in this proof, so nothing changes if the rules make a wild card keep its value for the whole round.

*Cards 1 to 10 under the other readings.* @tab-readings has a column for the deck without 0s. With division every deal clears: only the #fmt(R.no_zero.stuck) deals of @prop-oneten could be stuck, and the computer finds a way to clear each one, for example with $9 + 4 div 4$ or $3 + 8 - 8 div 8$. With any number of center cards per group only the first kind is left, since eleven cards with at most one odd card cannot all come from the eight 4s and 8s: #fmt(hand-facts.any_center.no_zero) deals, about 1 in #million(play.no_zero.total / hand-facts.any_center.no_zero) (@thm-any). The argument of @prop-wild does not need a 0 card (a wild card may still be worth 0), so with four wild kings the stuck deals are the same #fmt(R.no_zero.stuck), about 1 in #million(R.wild.no_zero_one_in). With only $+$ and $-$, parity blocks exactly #dp(PM.no_zero.parity_percent, 3)% of deals. Under the printed rules #dp(R.pairs.no_zero.percent, 2)% of deals are stuck, more than with a 0, partly because a 10 can now never be erased: its only partner was a 0.

= Is 10 special? <sec-targets>

@thm-big says that from seven cards on, a set of nonzero cards that cannot make 10 is caught by a remainder argument, with one exception of seven cards. Does the same happen for other targets? The program `targets.py` asks it of every target from 1 to 30.

Take a multiset of nonzero cards (values 1 to 10, at most four of each) and a target $t$. The multiset *makes* $t$ if one expression with $+$, $-$ and $times$ that uses every card once equals $t$. It is *blocked by a remainder* if, for some modulus $m$ from 2 to 12, no such expression leaves the remainder of $t$ on division by $m$. The *exceptions* are the multisets that do neither, and the *threshold* of $t$ is one more than the size of the largest exception. The moduli stop at 12 because a modulus larger than every value the cards can make would block for a reason that has nothing to do with remainders. For target 10 at sizes eight and above, @thm-big identifies the two families as the complete obstructions. At size seven there is one exception. Shorter hands have other obstructions: a single 2 misses 10 modulo 3 despite belonging to neither family.

The original check covered all multisets through #R.targets.max_cards cards. @tab-targets gives the thresholds for its targets, now verified through the full #deck.max_cards nonzero cards. The individual witnesses and least blocking moduli through eleven cards appear in @app-targets.

#let T = R.targets.by_target
#figure(
  caption: [Whole-deck thresholds for targets 1 to 30.],
  table(columns: 2, table.header([Threshold], [Number of targets]),
    ..R.targets.thresholds.map(s => (str(s), str(R.targets.threshold_counts.at(str(s))))).flatten()),
) <tab-targets>

Ten has the most common threshold, eight. Among the first thirty, the only target with threshold nine is 14: the eight cards #box[9 9 9 9 10 10 10 10] miss it. A separate listing of their #fmt(deck.example_14_values) attainable values confirms the exception. For targets 12 and 24, five is the only modulus occurring as the _least_ blocker from the threshold through eleven cards. Four 5s and four 10s also block both targets modulo 10.

*From eleven cards to forty.* For each larger multiset, try deleting a 1, two equal cards, or two consecutive cards. Restore them by multiplying by 1, adding their difference, or multiplying by their positive difference. A successful smaller expression therefore supplies a whole-hand expression. For any target still missing, try moduli 2 through 12. With at most two nonzero residues $x,y$, @lem-two rules out any residue outside $S(x,y)$. Over #fmt(deck.coverage.first().multisets) larger multisets and the first thirty targets, #fmt(deck.coverage.first().made) cases inherit a construction and the remaining #fmt(deck.coverage.first().blocked) have a modular obstruction. The checker treats an unexplained case as a failure.

*When does the threshold first reach ten?* The first target is #deck.first_above_nine.target. The single nine-card exception is #box[1 1 1 1 2 2 2 2 3]. Save two ones to make zero. The remaining cards have subset sums covering 0 through 13, so every residue modulo 2 through 12 is attainable with the whole hand. Yet those cards cannot make 131. @app-targets gives a short proof. Minimality comes from checking each smaller target over the whole deck.

*How this was checked.* `targets.py` and `verify_targets.py` supply and verify expression certificates through eleven cards for targets 1 to 30. An independent C++ program recomputes every published row, then checks targets 1 through 131 to the deck limit. It tries bounded constructions first. Anything left needs a full last-operation search or a modular obstruction. The bounds on its quick search can only discard potential witnesses. The command is `python erase/report.py whole_deck`.

= Relatives <sec-relatives>

Erase with full arithmetic belongs to a well-studied family of puzzles, in which you make a target from given numbers, using each once.

#figure(
  caption: [Neighboring games. All four allow $div$.],
  table(
    columns: (auto, 1fr),
    align: (left, left),
    table.hline(stroke: 0.6pt),
    table.header([Game], [What is known]),
    table.hline(stroke: 0.4pt),
    [#link("https://www.4nums.com/24_game/facts/")[24 game]], [#fmt(R.twenty_four.make.fraction) of the #fmt(R.twenty_four.hands) four-card hands (cards 1 to 13) can make 24],
    [#link("https://ja.wikipedia.org/wiki/%E3%83%86%E3%83%B3%E3%83%91%E3%82%BA%E3%83%AB")[Make 10]], [#R.make_ten.made of the #R.make_ten.hands sets of four digits can make 10; played in Japan on ticket and license-plate numbers],
    [#link("https://mkaz.blog/math/krypto-game-analysis/")[Krypto]], [61,910 of 2,968,875 games (2.09%) have no solution],
    [#link("https://arxiv.org/abs/1502.05450")[Countdown]], [#calc.round(R.countdown.exact_percent, digits: 1)% of the #million(R.countdown.problems) number rounds can be hit exactly],
    table.hline(stroke: 0.6pt),
  ),
)

In Erase you have seven cards, a free choice of how to group them, and center cards that never run out. The others demand a single expression, and all but Countdown must use every number.

*Two counts reproduced.* The search behind this note also recomputes two rows of the table. In the 24 game, four cards from 1 to 13, with repeats, give $binom(16, 4) = #fmt(R.twenty_four.hands)$ hands, to be combined with $+$, $-$, $times$ and $div$ and any brackets, each card used once. @tab-24 gives the exact counts under three rules for division, each checked against a brute-force listing of every order, operator and bracketing. The #fmt(R.twenty_four.make.fraction) matches the count given by #link("https://www.4nums.com/24_game/facts/")[4nums.com] and #link("https://gottfriedville.net/games/24/index.shtml")[gottfriedville.net], and #dec4(R.twenty_four.deck_chance.fraction) matches the chance on 4nums.com. Restricted to cards 1 to 9 and 1 to 10, the same search gives #R.twenty_four.up_to_9.at(0) of #R.twenty_four.up_to_9.at(1) and #R.twenty_four.up_to_10.at(0) of #R.twenty_four.up_to_10.at(1), as #link("http://www.boergens.de/make24/trivia/")[boergens.de] and #link("https://www.wheels.org/monkeywrench/?p=636")[monkeywrench] report. The #R.twenty_four.need_fraction.len() hands that make 24 only through a fraction are #R.twenty_four.need_fraction.map(h => box(h.map(str).join(" "))).join(", ", last: " and "), also as #link("https://puzzletip.com/24-game-solver/")[puzzletip.com] reports; for example $8 div (3 - 8 div 3) = 24$. Division adds #(R.twenty_four.make.fraction - R.twenty_four.make.nodiv) hands, and only #R.twenty_four.need_fraction.len() of those need a fraction. Erase's rule is, roughly, the "no division" row with a smaller target, cards from 0 to 10 and groups of any size. Without $div$ every value stays a whole number, which is why remainder arguments can rule hands out.

#figure(
  placement: auto,
  caption: [The 24 game: hands of four cards from 1 to 13 that make 24, under three rules for division, and the chance that four cards dealt from a 52-card deck form such a hand. Exact.],
  table(
    columns: (1fr, auto, auto),
    align: (left, right, right),
    table.hline(stroke: 0.6pt),
    table.header([Rule for division], [Hands], [Chance from a deck]),
    table.hline(stroke: 0.4pt),
    [Fractions allowed along the way], [#fmt(R.twenty_four.make.fraction) of #fmt(R.twenty_four.hands)], dec4(R.twenty_four.deck_chance.fraction),
    [Every intermediate result a whole number], [#fmt(R.twenty_four.make.integer)], dec4(R.twenty_four.deck_chance.integer),
    [No division], [#fmt(R.twenty_four.make.nodiv)], dec4(R.twenty_four.deck_chance.nodiv),
    table.hline(stroke: 0.6pt),
  ),
) <tab-24>

#let C = R.countdown
For Countdown, J.-M. Alliot (2015, Section 4.1.1, Table 2) counts a problem as one selection of six numbers (a multiset, so #fmt(C.selections) of them) and one of the #C.targets targets from 101 to 999, #fmt(C.problems) problems in all. Of these, #fmt(C.exact) (#C.exact_percent%) can be solved exactly. The search reproduces that count, with each number used at most once and every intermediate result a positive whole number. It also reproduces his other figures: #fmt(C.reach_every_target) selections reach every target, and #ms(1, 1, 2, 2, 3, 3) reaches none. His counts of problems whose nearest value is 1 to 4 away (#C.near_range.map(fmt).join(", ", last: " and ")) are reproduced too, once only values from 101 to 999 count as nearest; counting values of any size gives #fmt(C.near_any_1) at distance 1.

- *Hard in general, but not here.* Deciding whether $n$ numbers can make a target is #link("https://arxiv.org/abs/2011.11767")[NP-complete] for every set of operations from $+$, $-$, $times$, $div$ except $+$ alone and $times$ alone. Roughly, no known method avoids trying a huge number of possibilities as $n$ grows. For $+$, $-$ and $times$ the hardness is proved in the _weak_ sense: the hard cases there use large numbers. Cards stop at 10, so the result says nothing about Erase, and @thm-big points the other way. With small cards, more cards make 10 easier to reach, not harder.
- *Integer complexity.* @prop-ones is the Mahler–Popken problem in miniature: the #link("https://en.wikipedia.org/wiki/Integer_complexity")[integer complexity] of 10, the least number of 1s that make 10 with $+$ and $times$, is 7, one more than the six 1s of the proof of @prop-ones.
- *Fractions are rarely needed.* Of the #R.make_ten.made Make 10 sets that work, #R.make_ten.fraction_only.len() need a fraction along the way (#R.make_ten.fraction_only.map(h => h.map(str).join("")).join(", ", last: " and ")), and of the #fmt(R.twenty_four.make.fraction) solvable 24-game hands only #R.twenty_four.need_fraction.len() do. Erase behaves the same way, since requiring every division to come out whole changes none of its counts (@tab-house). The `make_ten`, `twenty_four` and `variants` sections of `report.py` compute these figures.
- *Different digits help.* Any four different digits from 1 to 9 make 10 with $+$, $-$, $times$ and $div$; the exact search finds solutions for all #R.make_ten.distinct_nonzero sets. For seven nonzero cards, @thm-big gives a different guarantee. Outside the two families, all seven cards make 10 without division, except for #box[1 6 6 7 7 7 7]. That hand needs to leave one 7 out.

= Open questions <sec-open>

#shared(readme, "open")

= How this was checked <sec-check>

@tab-status distinguishes the hand proofs, exhaustive counts and simulations. @fig-map shows which results use the theorem on big hands.

#[
#show figure: set block(breakable: phone)
#set table.cell(breakable: false)
#figure(
  caption: [How each claim is known, grouped by method. @tab-results lists the main results one by one.],
  [#table(
    columns: if phone { (0.3fr, 0.7fr) } else { (auto, 1fr) },
    align: (left, left),
    table.hline(stroke: 0.6pt),
    table.header([Method], [Claims]),
    table.hline(stroke: 0.4pt),
    [By hand], [@prop-dead; silent cards, the congruence test and the five moduli (@thm-test, @thm-five); the wastebasket and hands with a zero (@thm-zero); three ones (@prop-ones); parity and pairs only, with exact counts; wild cards (@prop-wild); big hands (@thm-big, @app-seven), and through it @thm-single, @thm-class, @thm-any and @prop-oneten],
    [By exhaustive count], [the count of #fmt(R.deals.stuck) and the other exact entries of @tab-readings, including pairs only and addition only; the playing rules in @sec-play, the whole-deck target study, the hand-size table; the counts with division and with no center cards; @fig-seven and @app-lists],
    [By simulation], [seeded comparisons with the exact play counts, including the addition-only check in @sec-other],
    [Open], [the questions in @sec-open],
    table.hline(stroke: 0.6pt),
  ) <phone-breaks>],
) <tab-status>
]

#figure(
  alt: "A map of the proof. Silent cards lead to the congruence test, then to the five moduli, and to the two families. Negatives flip and the wastebasket lead to hands with a 0. The two families, hands with a 0 and big hands lead to the single group theorem, and the single group theorem and the two families lead to the classification. The single group theorem and the classification rest on big hands.",
  kind: image,
  if phone { text(10.5pt, {
    set par(leading: 0.35em)
    grid(
      columns: (0.42fr, 0.58fr),
      align: left, inset: (x: 5pt, y: 6pt),
      stroke: (bottom: 0.4pt + luma(75%)),
      [*Result*], [*Uses*],
      [Congruence test \ @thm-test], [Silent cards \ @lem-one, @lem-two],
      [Two families \ @def-families], [Silent cards \ @lem-one, @lem-two],
      [Five moduli \ @thm-five], [Congruence test \ @thm-test],
      [Hands with a 0 \ @thm-zero], [Negatives flip (@lem-flip) and the wastebasket (@lem-waste)],
      [*Single group* \ @thm-single], [Two families, hands with a 0, and *big hands* (@thm-big)],
      [*Classification* \ @thm-class], [Two families and the single-group theorem],
    )
  }) } else { diagram(
    spacing: (5mm, 8.5mm), edge-stroke: 0.9pt, mark-scale: 70%, edge-corner-radius: 8pt,
    blob((0, 0), [silent cards \ #text(8pt)[@lem-one, @lem-two]], tint: green, name: <sil>),
    blob((1.5, 0), [negatives flip \ #text(8pt)[@lem-flip]], tint: green, name: <flip>),
    blob((2.8, 0), [wastebasket \ #text(8pt)[@lem-waste]], tint: green, name: <waste>),
    blob((4.2, 0), [big hands \ #text(8pt)[@thm-big]], tint: purple, dashed: true, name: <big>),
    blob((-0.4, 1), [congruence test \ #text(8pt)[@thm-test]], tint: green, name: <test>),
    blob((1.0, 1), [two families \ #text(8pt)[@def-families]], tint: green, name: <fam>),
    blob((2.5, 1), [hands with a 0 \ #text(8pt)[@thm-zero]], tint: green, name: <zero>),
    blob((-0.4, 2), [five moduli \ #text(8pt)[@thm-five]], tint: green, name: <five>),
    blob((3.4, 2), [*single group* \ #text(8pt)[@thm-single]], tint: purple, dashed: true, name: <single>),
    blob((2.0, 3), [*classification* \ #text(8pt)[@thm-class]], tint: purple, dashed: true, name: <class>),
    {
      let carry(..args, paint) = edge(..args, "-|>", stroke: paint)
      carry(<sil>, <test>, green)
      carry(<test>, <five>, green)
      carry(<sil>, <fam>, green)
      carry(<fam>, <single>, green)
      carry(<fam>, <class>, green)
      carry(<flip>, <zero>, luma(45%))
      carry(<waste>, <zero>, luma(45%))
      carry(<zero>, <single>, luma(45%))
      carry(<big>, <single>, purple)
      carry(<single>, <class>, purple)
    },
  ) },
  caption: if phone { [The dependencies of the proof. The last two rows use the theorem on big hands (@thm-big). @thm-any, for groups that may use any number of center cards, also uses the families, the wastebasket and @thm-big.] }
    else { [The map of the proof. Purple boxes with dashed borders are the theorem on big hands (@thm-big) and what uses it; green boxes with solid borders do not need it. Arrows carry silent cards and the families (green), the wastebasket (grey) or big hands (purple). @thm-any, for groups that may use any number of center cards, rests on the families, the wastebasket and @thm-big.] },
) <fig-map>

*Certificates for @thm-big.* The proof in @app-seven does not need them; they are a second check. The search emits one expression per eligible hand at sizes seven and eight. The checker enumerates the cases independently and parses expressions with Python’s own parser. It accepts only card values and the three operations. @lst-check shows the actual check on the value and leaves. The checker also rejects missing cases and duplicate records.

#figure(
  kind: raw,
  caption: [Checking an expression, from the search or from the proof in @app-seven.],
  wide(w: 5.4in)[#raw("def check(" + read("../verify_certs.py").split("def check(").last().split("def main(").first().trim(at: end), block: true, lang: "python")],
) <lst-check>

#idea[what z3 does][z3 is a program that hunts for counterexamples. Given a claim about whole numbers, such as “if $a$ and $b$ are even, then $a + b$ is even,” it looks for numbers that make the claim false, by reasoning about the claim rather than by trying numbers one at a time. When it reports that there are none, the claim holds for _all_ whole numbers, including ones far too big to try.]

*Machine checks of the hand proofs.* The arithmetic behind the lemmas on silent cards, the wastebasket and signs was stated for all integers and given to the #link("https://github.com/Z3Prover/z3")[z3] solver, which found no counterexample. Congruences are written as $a - b = m k$ with an explicit witness $k$, so no check has to range over “for all” or “there exists.” The solver checks the steps; the induction that strings them together is the usual one on expression trees. The reduction in @thm-big is a separate argument, which z3 did not check. A program replays it on every eligible eight-card hand and on 25 random hands of each size from eight to forty.

#figure(
  placement: auto,
  caption: [Machine-checked steps. All but the one for @thm-five use z3.],
  table(
    columns: (auto, 1fr),
    align: (left, left),
    table.hline(stroke: 0.6pt),
    table.header([Result], [What was confirmed]),
    table.hline(stroke: 0.4pt),
    [@lem-one], [$+$ and $-$ keep $plus.minus x$; reversed $-$ flips its sign; $times$ by a silent value erases it],
    [@lem-two], [sums, differences and products of $plus.minus x$ and $plus.minus y$ land in $S(x, y)$, which is closed under negation],
    [@thm-five], [the mod-8 test implies the mod-4 test, for all 121 pairs of hand and center card, by trying each pair],
    [@lem-waste], [signed sums, differences and products stay in $plus.minus V$],
    [@lem-flip], [the three sign identities used in the step],
    [@lem-size], [$|a plus.minus b| <= |a| + |b|$ and $|a b| = |a| |b|$],
    table.hline(stroke: 0.6pt),
  ),
)

*Independent checks of the impossibilities.* A second encoding, as straight-line programs (pick two unused values, combine them, repeat), confirms with z3 that the ten six-card survivors of @fig-seven have no part making 10. Bit-vectors (binary numbers of a fixed width) of 26 bits are exact here, because six cards of value at most 10 never exceed $11^6 < 2^25$ in absolute value. By @lem-size it is enough to bound the value with every $-$ replaced by $+$; that value plus 1 is at most the product of $c + 1$ over the cards $c$, because $(a + b) + 1$ and $a b + 1$ are both at most $(a + 1)(b + 1)$. A third engine, the classic 24-game search over states, confirms that $#ms(1,6,6,7,7,7,7)$ cannot make 10 with all its cards.

*Independent counts.* `count.py` searches partitions for individual hand and center patterns. `exact_play.py` combines sets of center patterns and weighs them by the number of physical deals. Both give #fmt(R.deals.stuck).

*Code.* Everything can be rerun from the `erase` folder of the code that accompanies this note, with the Python standard library, a C++20 compiler for the whole-deck target study, and `z3-solver` for the SMT checks. @tab-results lists each result with how it is known, as the README does, and these are the checks behind it:

#[
// Keep the print table. On phones, each result travels with its value and evidence.
#context if not phone and target() != "html" { pagebreak(weak: true) }
#set table(inset: (x: 4pt, y: 2.6pt), stroke: (_, y) => if y > 1 { (top: 0.3pt + luma(80%)) })
#set table.cell(breakable: false)
#show figure: set block(breakable: true)
#figure(
  kind: table,
  caption: [The main results and how each is known. @tab-status groups claims by method.],
  if phone {
    set align(left)
    set text(size: 11.5pt)
    set par(leading: 0.5em, spacing: 0.5em)
    let rows = section(readme, "results").split("\n").filter(line => line.starts-with("|")).slice(2)
    for row in rows {
      let cells = row.split("|").slice(1, -1).map(cell => cmarker.render(
        cell.trim(), heading-labels: none, set-document-title: false,
      ))
      assert(cells.len() == 3, message: "each result needs a value and its evidence")
      block(breakable: false, above: 0.8em, below: 0.8em)[
        *#cells.at(0)*

        #cells.at(1)

        #cells.at(2)
      ]
    }
  } else { text(size: 9.5pt, shared(readme, "results", columns: (1fr, 1.2fr, 1.2fr))) },
) <tab-results>
]

#shared(readme, "checks")


*Typesetting.* Typst, with the packages fletcher, lilaq and codly.

// ---------- appendices ----------
#show figure.where(kind: table): set text(size: 10pt)
#counter(heading).update(0)
#set heading(hanging-indent: 0pt)
#set heading(numbering: (..n) => "Appendix " + numbering("A.", ..n.pos()))

= Seven cards, by hand <app-seven>

This appendix proves the seven-card case of @thm-big. Take seven nonzero cards, at most four of each value, in neither family and different from $#ms(1,6,6,7,7,7,7)$. We find a few cards that make 10 and look at the cards left over. If those contain a homemade 0, multiply it by the rest of the spare cards and add it to the 10. If nothing is left over, there is nothing to do.

A homemade 0 need not come from two equal cards. Two separate groups with the same sum will do, as $(1 + 4) - 5$.

#lemma(title: [five cards hide a zero])[
  Any five cards with values from 1 to 10 contain two equal cards or two separate groups with the same sum.
] <lem-five>

#proof[
  Suppose not. The five cards $x_1, dots, x_5$ have $2^5 = 32$ parts, counting the empty one, and all their sums differ: if two parts had the same sum, removing the cards they share would leave two separate groups with the same sum. Put a sign in front of each card instead. The value $plus.minus x_1 plus.minus x_2 plus.minus dots.c plus.minus x_5$ is twice the sum of the plus cards minus the sum of all five, so the 32 signed values also differ, and all have the same parity. Each comes with its negative, so none is 0. The 16 positive ones are at least $1, 3, 5, dots, 31$, and the average of all the squares is at least

  #eqalt("(1 squared plus 3 squared plus and so on up to 31 squared) divided by 16 equals 341.", $ (1^2 + 3^2 + dots.c + 31^2) / 16 = 341. $)

  Now multiply the squares out. The mixed terms $plus.minus 2 x_i x_j$ cancel in the average, which is therefore $x_1^2 + dots.c + x_5^2$. The cards are different, so this is at most $100 + 81 + 64 + 49 + 36 = 330$, a contradiction.
]

*Step 1. A 10, or two cards that make 10.* At least five cards are left over, and @lem-five finds their 0. This settles #fmt(R.hand_proof.ten + R.hand_proof.pair) of the #fmt(R.certificates.by_size.at("7") - 1) hands.

From here on no two cards make 10. So the hand has no 10, at most one 5, and only one value from each of the pairs 1 and 9, 2 and 8, 3 and 7, 4 and 6. If it has a 5, it has no 2.

*Step 2. Four or more different values.* Take any four different values in the hand, or all five if there are five. Some three or four of them make 10, one card of each. This uses only that no two of the values make 10. If there is a 5, look for a 1 or a 9 and for a 4 or a 6:

#eqalt("1+4+5, 5+6-1, 5+9-4, 6+9-5.", $ 1 + 4 + 5, quad 5 + 6 - 1, quad 5 + 9 - 4, quad 6 + 9 - 5. $)

If either pair is missing, the values include an 8 (a 2 is ruled out) and a 3 or a 7: use $5 + 8 - 3$ or $7 + 8 - 5$. If there is no 5, there is exactly one value from each of the four pairs, and @tab-four lists all sixteen cases.

#figure(
  kind: table,
  caption: [Four values with no 5 and no two making 10. The last column is a zero hidden in the four values themselves.],
  [#table(
    columns: (auto, auto, auto), align: (left, left, left), inset: (x: 7pt, y: 3pt),
    table.hline(stroke: 0.6pt),
    table.header([Values], [Make 10], [Equal sums]),
    table.hline(stroke: 0.4pt),
    [1 2 3 4], [$2 times (1 + 4)$], [$1 + 2 = 3$],
    [1 2 3 6], [$1 + 3 + 6$], [$1 + 2 = 3$],
    [1 2 4 7], [$1 + 2 + 7$], [$1 + 2 + 4 = 7$],
    [1 2 6 7], [$1 + 2 + 7$], [$1 + 6 = 7$],
    [1 3 4 8], [$3 + 8 - 1$], [$1 + 3 = 4$],
    [1 3 6 8], [$1 + 3 + 6$], [$1 + 8 = 3 + 6$],
    [1 4 7 8], [$4 + 7 - 1$], [$1 + 7 = 8$],
    [1 6 7 8], [$1 + 7 + 8 - 6$], [see below],
    [2 3 4 9], [$3 + 9 - 2$], [$2 + 3 + 4 = 9$],
    [2 3 6 9], [$3 + 9 - 2$], [$3 + 6 = 9$],
    [2 4 7 9], [$2 times 7 - 4$], [$2 + 7 = 9$],
    [2 6 7 9], [$7 + 9 - 6$], [$2 + 7 = 9$],
    [3 4 8 9], [$4 + 9 - 3$], [$3 + 9 = 4 + 8$],
    [3 6 8 9], [$3 times 6 - 8$], [$3 + 6 = 9$],
    [4 7 8 9], [$8 + 9 - 7$], [see below],
    [6 7 8 9], [$8 + 9 - 7$], [$6 + 9 = 7 + 8$],
    table.hline(stroke: 0.6pt),
  ) <phone-breaks>],
) <tab-four>

Now find the 0. Suppose we can set aside two equal cards and still have four different values among the other five. Apply the recipes to those four values, and the two equal cards are left over. This works with five different values, since some value repeats. It also works with four values if one of them appears three times.

Otherwise three of the four values appear twice and the fourth once. A 5 can only be the single card, and every recipe with a 5 uses it. Whenever a three-card recipe uses the single card, the four cards left over come from three values, so two are equal. If it does not, the cards left over are one of each value, and the last column of @tab-four gives the 0.

Two rows need care. For 1 6 7 8 with two 8s, use $8 + 8 - 6$. The four cards left over come from 1, 6 and 7. They include a repeated value, because at least one of those three appeared twice and lost no card. With a single 8, use $1 + 7 + 8 - 6$, which leaves 1, 6 and 7, and $1 + 6 = 7$. For 4 7 8 9, the listed recipe uses the single card unless that is the 4. Then use $7 + 7 - 4$, which leaves 8 8 9 9.

*Step 3. At most three values, joined by a repeated card.* A three-card recipe now always leaves four cards from at most three values, so two are equal. @tab-double lists the recipes that use two copies of a value $a$ and one of another value $b$.

#figure(
  kind: table,
  caption: [Two copies of $a$ and one of $b$. The last column holds the other values that are neither listed with $a$ nor make 10 with it.],
  [#table(
    columns: (auto, 1fr, auto), align: (center, left, left), inset: (x: 6pt, y: 3.5pt),
    table.hline(stroke: 0.6pt),
    table.header([$a$], [Recipes], [Other $b$]),
    table.hline(stroke: 0.4pt),
    [1], [$5 times (1 + 1)$, #h(0.3em) $1 + 1 + 8$], [2 3 4 6 7],
    [2], [$2 times (2 + 3)$, #h(0.3em) $2 + 2 times 4$, #h(0.3em) $2 + 2 + 6$, #h(0.3em) $2 times (7 - 2)$], [1 9],
    [3], [$1 + 3 times 3$, #h(0.3em) $3 + 3 + 4$], [2 5 6 8 9],
    [4], [$2 + 4 + 4$], [1 3 5 7 8 9],
    [6], [$6 + 6 - 2$], [1 3 5 7 8 9],
    [7], [$7 + 7 - 4$], [1 2 5 6 8 9],
    [8], [$8 + 8 - 6$], [1 3 4 5 7 9],
    [9], [$9 + 9 - 8$], [2 3 4 5 6 7],
    table.hline(stroke: 0.6pt),
  ) <phone-breaks>],
) <tab-double>

If no recipe applies, then for each repeated value, every other value in the hand is in its last column. At least two values repeat, since otherwise the hand has at most $4 + 1 + 1 = 6$ cards. Two repeated values must each be in the other's last column. Reading the table, that leaves fourteen pairs: 12, 14, 16, 17, 29, 36, 38, 39, 48, 49, 67, 69, 78 and 79.

*Step 4. Exactly two values.* Both repeat, four of one and three of the other. The pairs 36, 39, 69 and 48 are in the families. For seven more, a short recipe leaves at least three cards from two values, so two are equal:

#eqalt("2 times (1+2+2), 1+1+4+4, 6+6-1-1.", $ 2 times (1 + 2 + 2), quad 1 + 1 + 4 + 4, quad 6 + 6 - 1 - 1, $)
#eqalt("1+1+1+7, 2 times (9-2-2).", $ 1 + 1 + 1 + 7, quad 2 times (9 - 2 - 2), $)
#eqalt("8+8-3-3, 9+9-4-4.", $ 8 + 8 - 3 - 3, quad 9 + 9 - 4 - 4. $)

The pairs 67, 78 and 79 give six hands. In the first six rows of @tab-listed, either the recipe uses every card or two equal cards are left.

*Step 5. Exactly three values.* Let $a$ and $b$ be two repeated values from the fourteen pairs. The third value $c$ must be in the last column for both. It appears only once, unless all three values repeat. Then each two of them are among the fourteen pairs, which happens only for #box[1 6 7], #box[3 6 9] and #box[6 7 9]. @tab-third lists what remains. Nothing remains for 12 and 29. For 48 the third value is a single odd card, so the hand is in the 4-family.

#figure(
  kind: table,
  caption: [Two repeated values and a third. Hands of 3s, 6s and 9s are in the 3-family.],
  [#table(
    columns: (auto, 1fr), align: (left, left), inset: (x: 6pt, y: 3.5pt),
    table.hline(stroke: 0.6pt),
    table.header([$a b$], [Third value and recipe]),
    table.hline(stroke: 0.4pt),
    [14], [3: $3 times 4 - 1 - 1$; #h(0.3em) 7: $4 + 7 - 1$],
    [16], [3: $1 + 3 + 6$; #h(0.3em) 7: @tab-listed],
    [17], [2: $1 + 2 + 7$; #h(0.3em) 6: @tab-listed],
    [36], [5: $3 times 6 - 5 - 3$; #h(0.3em) 8: $3 times 6 - 8$; #h(0.3em) 9: 3-family],
    [38], [5: $5 + 8 - 3$; #h(0.3em) 9: $3 times (9 - 3) - 8$],
    [39], [2: $3 + 9 - 2$; #h(0.3em) 5: $9 + 9 - 5 - 3$; #h(0.3em) 6: 3-family],
    [49], [3: $4 + 9 - 3$; #h(0.3em) 5: $5 + 9 - 4$; #h(0.3em) 7: $4 times 7 - 9 - 9$],
    [67], [5: $5 + 6 + 6 - 7$; #h(0.3em) 9: $7 + 9 - 6$; #h(0.3em) 1 or 8: @tab-listed],
    [69], [3: 3-family; #h(0.3em) 5: $6 + 9 - 5$; #h(0.3em) 7: $7 + 9 - 6$],
    [78], [1: $1 + 8 + 8 - 7$; #h(0.3em) 5: $7 + 8 - 5$; #h(0.3em) 9: $8 + 9 - 7$],
    [79], [2: $2 times (7 + 7 - 9)$; #h(0.3em) 5: $5 times (9 - 7)$; #h(0.3em) 6: $7 + 9 - 6$],
    table.hline(stroke: 0.6pt),
  ) <phone-breaks>],
) <tab-third>

A three-card recipe leaves four cards from three values, so two are equal. A four-card recipe leaves three cards. It uses $c$, which appears only once in those rows, so the three left over come from two values and two are equal.

*Step 6. The last hands.* With 6, 7 and 8, the 8 appears once, because $8 + 8 - 6$ is a recipe. That gives three hands. With 1, 6 and 7, suppose there are at least two 1s and two 6s. Then $6 + 6 - 1 - 1$ leaves three cards from 1, 6 and 7. Either two are equal or $1 + 6 = 7$. Otherwise there is a single 6 or a single 1, which gives six hands. One of them is the exception, and @tab-listed settles the other five. #h(1fr)$qed$

#figure(
  kind: table,
  caption: [The hands settled one at a time, with the cards left over.],
  [#table(
    columns: (auto, 1fr, auto), align: (left, left, left), inset: (x: 5pt, y: 3.5pt),
    table.hline(stroke: 0.6pt),
    table.header([Hand], [Makes 10], [Left]),
    table.hline(stroke: 0.4pt),
    [6 6 6 6 7 7 7], [$6 times 7 - 7 - 7 - 6 - 6 - 6$], [none],
    [6 6 6 7 7 7 7], [$7 + 7 + 7 + 7 - 6 - 6 - 6$], [none],
    [7 7 7 7 8 8 8], [$8 + 8 + 8 - 7 - 7$], [7 7],
    [7 7 7 8 8 8 8], [$8 + 8 + 8 times (8 - 7) - 7 - 7$], [none],
    [7 7 7 7 9 9 9], [$7 + 7 + 7 times (9 - 7) - 9 - 9$], [none],
    [7 7 7 9 9 9 9], [$(9 - 7) times (7 + 7 - 9)$], [9 9],
    [6 6 6 6 7 7 8], [$6 + 6 + 6 - 8$], [6 7 7],
    [6 6 6 7 7 7 8], [$6 + 6 + 6 - 8$], [7 7 7],
    [6 6 7 7 7 7 8], [$7 + 7 + 8 - 6 - 6$], [7 7],
    [1 1 1 1 6 7 7], [$(1 + 1) times (6 - 1)$], [1 7 7],
    [1 1 1 6 7 7 7], [$(1 + 1) times (6 - 1)$], [7 7 7],
    [1 1 6 7 7 7 7], [$1 + 1 + 7 + 7 - 6$], [7 7],
    [1 6 6 6 6 7 7], [$6 + 6 + 6 - 7 times (7 - 6) - 1$], [none],
    [1 6 6 6 7 7 7], [$6 + 6 + 6 - 7 - 1$], [7 7],
    table.hline(stroke: 0.6pt),
  ) <phone-breaks>],
) <tab-listed>

= Sample certificates <app-certs>

A few cases of @thm-big and its consequences, each a single expression using every card listed. Most follow the pattern of @sec-big: a ten-maker, plus a homemade 0 or 1 to absorb the rest.

#figure(
  caption: [Single expressions that clear a whole hand.],
  [#table(
    columns: if phone { (1fr,) } else { (auto, 1fr) },
    align: (left, left),
    table.hline(stroke: 0.6pt),
    table.header(..if phone { ([Cards and expression],) } else { ([Cards], [Expression]) }),
    table.hline(stroke: 0.4pt),
    [4 4 5 5 6 8 9 (the sheet's hand)], [$(4 + 6) + (5 - 5) times 4 times 8 times 9$],
    [1 2 3 4 5 6 7], [$(4 + 6) + (1 + 2 - 3) times 5 times 7$],
    [1 1 1 1 2 2 2], [$2 times (2 + 2 + 1) times 1 times 1 times 1$],
    [7 7 7 8 8 8 9], [$(9 + 8 - 7) + (7 - 7) times 8 times 8$],
    [9 9 9 9 10 10 10], [$10 times (10 - 9) + (9 - 9) times 9 times 10$],
    [3 3 3 3 6 6 6 with center 1], [$(3 times 3 + 1) + (6 - 6) times 3 times 3 times 6$],
    [0 2 3 5 7 8 9], [$(3 + 7) + (2 times 5 times 8 times 9) times 0$],
    [1 6 6 7 7 7 7 with center 2], [$(1 + 2 + 7) + (6 - 6) times 7 times 7 times 7$],
    table.hline(stroke: 0.6pt),
  ) <phone-breaks>],
)

= The stuck hands, listed <app-lists>

*The ten survivors of @fig-seven.* These are the ten-free multisets of six nonzero cards outside both families.

#figure(
  caption: [Ten-free sets of six nonzero cards.],
  [#table(
    columns: if phone { (1fr,) } else { (auto, 1fr) },
    align: (left, left),
    table.hline(stroke: 0.6pt),
    table.header(..if phone { ([Cards and reason],) } else { ([Cards], [Why]) }),
    table.hline(stroke: 0.4pt),
    [1 1 7 7 7 7 #if phone [\ ] else [·] 1 6 7 7 7 7 #if phone [\ ] else [·] 1 7 7 7 7 8 \ 6 6 7 7 7 7 #if phone [\ ] else [·] 6 7 7 7 7 8 #if phone [\ ] else [·] 7 7 7 7 8 8], [four silent 7s and two cards worth $plus.minus 1$ mod 7; remainder 3 is out of reach (@lem-two)],
    [2 2 9 9 9 9 #if phone [\ ] else [·] 2 7 9 9 9 9 #if phone [\ ] else [·] 7 7 9 9 9 9], [four silent 9s and two cards worth $plus.minus 2$ mod 9; remainder 1 is out of reach],
    [6 6 6 7 7 7], [no remainder rules it out ($7 - 6 - 6 - 6 equiv 3$ mod 7); checked by z3],
    table.hline(stroke: 0.6pt),
  ) <phone-breaks>],
)

*The #variants.missed.len() hands the congruence test misses.* Each hand is dead exactly when every center card has one of the values listed beside it. Every one of them has at least two 0s. The last column counts the deals the test misses. For five of the hands, some centers drawn from the same list are caught by the test and counted in @tab-shapes instead.

#for start in range(0, variants.missed.len(), step: 8) [
  #block(breakable: false)[
    #table(columns: (1.2fr, 1fr, auto), inset: 3pt,
      table.header([Hand], [Center from], [Deals]),
      ..variants.missed.slice(start, calc.min(start + 8, variants.missed.len())).map(x =>
        (x.hand.map(str).join(" "), x.center.map(str).join(" "), fmt(x.deals))).flatten(),
    ) <phone-breaks>
  ]
]

= Counting deals <app-count>

All counts treat the 44 cards as distinct. Take a value pattern, and let $h_v$ and $c_v$ count the cards of value $v$ in the hand and in the center. The pattern stands for
#eqalt("The product, over the values v from 0 to 10, of 4 choose h v times 4 minus h v choose c v.", $ product_(v = 0)^(10) binom(4, h_v) binom(4 - h_v, c_v) $)
deals: choose which of the four cards of value $v$ go to the hand, then which of the remaining ones go to the center. Summing this over the #fmt(variants.dead_patterns) stuck value patterns gives #fmt(R.deals.stuck), and summing over all #fmt(play.zero.patterns) patterns gives $binom(44, 7) binom(37, 4)$. The #fmt(play.zero.hands) possible hands, as value patterns, are what the counting program walks through.

= Answers to the puzzles <app-answers>

*The stuck hand (@sec-stuck).* With $+$, $-$ and $times$ there is no answer: @prop-dead proves it. With $div$ there is one, $8 + 8 div 4 = 10$, which erases two 8s and a 4. The numbers next to 10 that can be made are 9, as $9 + 4 - 4$, and 11, as $8 + 3$.

*1, 6, 7 and 7 (@sec-waste).* The closest is 9, as $7 + 7 - 6 + 1$. Neither 10 nor 11 can be made, so above 10 the nearest is 12, as $6 + 7 - 1$.

*1, 1, 1 and 3 (@sec-waste).* The biggest is 9, as $(1 + 1 + 1) times 3$. @prop-ones explains why nothing bigger is possible.

*1 to 7 (@sec-big).* One answer is $(4 + 6) + (1 + 2 - 3) times 5 times 7 = 10$. The bracket $1 + 2 - 3$ is a homemade 0, which swallows the 5 and the 7. There are many others.

#[
#set par(justify: false)
*More puzzles (@sec-puzzles).*
+ (a)~$2 times 3 + 4$. (b)~$(1 + 4) times 2$. (c)~$3 times 6 - 8$. (d)~$(9 - 4) times 2$.
+ (a)~$2 times 2 times 2 + 2$. (b)~$(1 + 1) times (1 + 4)$. (c)~$3 times 3 + 9 - 8$. (d)~$4 times 7 - 9 - 9$. With $div$, three of the cards in (c) would already do: $9 + 3 div 3 = 10$.
+ (a) The hand has three odd cards, 1, 3 and 7, and no center card is odd. With $+$ and $-$, every group holds an even number of odd cards (@prop-parity), so one odd card is always left over. (b)~$7 times 1 + 3$, then $2 + 8$, then $4 + 6$. Multiplying by 1 changes nothing, so the 1 can join the 7 and the 3 without changing their total.
+ $(1 + 1) times 5$ with the center 5, $3 times 3 + 1$ with the center 3, and $6 + 6 + 3 - 5$ with the center 5 again. Center cards stay, so using the 5 twice is allowed. There are other answers.
+ (a)~$2 times 5 times (9 - 8)$, with a homemade 1. Plain $8 + 9 - 5 - 2$ works too. (b)~$(3 + 7) + (5 - 5) times 8 times 9 times 9$, with a homemade 0.
+ $1 + 1 + 8$ with the center 8, then $3 + 3 + 4$ and $3 times 4 + 3 - 5$, both with the center 4. Without $times$ it cannot be done: the hand has seven odd cards and the center has none (@prop-parity).
]

= Targets and the first threshold of ten <app-targets>

For each target below, the listed moduli occur as the _least_ blocker between its threshold and eleven cards. Misses counts the unblocked hands one card below the threshold that cannot make the target. The example is one of them.

#for start in range(0, 30, step: 5) [
  #block(breakable: false)[
    #set text(size: if phone { 9pt } else { 11pt })
    #table(columns: if phone { (31pt, 45pt, 48pt, 32pt, 1fr) } else { (40pt, 60pt, 70pt, 45pt, 1fr) }, inset: (x: 0pt, y: 3pt),
      align: (right, right, left, right, left), column-gutter: if phone { 7pt } else { 12pt },
      table.header([Target], [Threshold], [Moduli], [Misses], [Example]),
      ..T.pairs().slice(start, start+5).map(((t, x)) => (t,
        [#x.threshold], [#x.moduli.map(str).join(", ")], [#x.below], [#x.example.map(str).join(" ")]
      )).flatten()) <phone-breaks>
  ]
]

*Why the nine cards miss 131.* Expand each 2 and the 3 into sums of ones. A solution would use fifteen ones. Write $M(k)$ for the largest magnitude attainable with $k$ ones. Splitting at the root gives the maximum of the sums and products of the maxima for each split. For one through fifteen ones these maxima are 1, 2, 3, 4, 6, 9, 12, 18, 27, 36, 54, 81, 108, 162, 243.

The values 11, 22, 26, 33, 44, 65, 66, 130 and 132 require at least 8, 10, 10, 11, 12, 13, 13, 15 and 15 ones respectively. Check the bounds in order. For a claimed minimum $k$, a sum or difference on $k-1$ leaves reaches at most $1+M(k-2)$, which is too small in each case. For a product try the factor pairs. For example, 26 needs $2 times 13$, costing at least $2+8$ ones. For 132 the pairs are $2 times 66$, $3 times 44$, $4 times 33$, $6 times 22$, and $11 times 12$; each costs at least fifteen. A factor of magnitude one leaves still fewer cards for the other factor.

On fourteen ones a sum reaches at most 109, and a product of magnitude 131 needs a factor of magnitude 131 because it is prime. Thirteen ones reach only 108. On fifteen ones a product fails for the same reason. A sum or difference with at least two leaves on each side reaches at most 110. Splitting off one leaf requires 130 or 132 on the other side, and each already needs fifteen ones.

= Words and symbols <app-words>

#[
// on a phone the glossary is longer than a page, so it breaks there (its header repeats)
#show figure: set block(breakable: phone)
#figure(
  caption: [Words and symbols used in this note.],
  [#table(inset: (x: 6pt, y: 3pt),
    columns: if phone { (0.6fr, 1fr) } else { (auto, 1fr) },
    align: (left, left),
    table.hline(stroke: 0.6pt),
    table.header([Word or symbol], [Meaning]),
    table.hline(stroke: 0.4pt),
    [$a equiv b space (mod m)$], [“$a$ is congruent to $b$ mod $m$.” Both leave the same remainder on division by $m$ (@fig-clock).],
    [$plus.minus$], [“plus or minus”: either sign.],
    [$3 + 2 times 4$], [Multiply before adding or subtracting, unless brackets say otherwise: $3 + 8 = 11$.],
    [$-3$], [A negative number, read “minus 3”: 3 below zero.],
    [${4, 4, 8}$], [A bag of cards, a _multiset_: repeats count, order does not.],
    [$x in A$], [“$x$ is in $A$.”],
    [$A union B$], [“$A$ together with $B$.”],
    [$|v|$], [The size of $v$, ignoring its sign: $|-3| = 3$.],
    [$binom(n, k)$], [“$n$ choose $k$”: the number of ways to pick $k$ things from $n$.],
    [$V(M)$], [Every number the cards of $M$ can make, each card used once.],
    [$S(x, y)$], [What two loud cards $x$ and $y$ can make at most, mod $m$: 0, $plus.minus x$, $plus.minus y$, $plus.minus x plus.minus y$ and $plus.minus x y$.],
    [modulus], [The number of hours on the clock: the $m$ in “mod $m$”.],
    [deal], [Seven hand cards and four center cards.],
    [value pattern], [A deal with the suits forgotten: only the card values.],
    [expression], [A calculation that uses each of its cards exactly once.],
    [part], [Some of the cards, at least one.],
    [group], [Hand cards and at most one center card that make 10 and are erased together.],
    [stuck], [The hand cannot be cleared, however the cards are grouped.],
    [dead], [No card at all can be erased.],
    [homemade 0, homemade 1], [A 0 made from two equal cards, as $7 - 7$; a 1 made from two cards that differ by 1, as $9 - 8$.],
    [silent, loud], [A card is silent mod $m$ if $m$ divides it, loud otherwise.],
    [tame], [Odd, or a multiple of 4. Ten is not tame.],
    [parity], [Whether a number is odd or even.],
    [induction], [A proof that checks the smallest pieces, then that joining pieces keeps the property, so that it climbs to the whole (@fig-trees).],
    [3-family, 4-family], [All multiples of 3; or no 2, 6 or 10 and at most one odd card.],
    [ten-free], [No part of two or more cards makes 10.],
    [certificate], [A written answer that anyone can check.],
    [lemma, theorem], [A stepping stone; a main result. A proposition is a single fact.],
    [$qed$], [The end of a proof.],
    table.hline(stroke: 0.6pt),
  ) <phone-breaks>],
)
]

#block(breakable: phone)[
#heading(numbering: none, level: 1)[Sources]
#set text(size: 9pt)
- #link("https://kcm.nku.edu/mathfactfluency/docs/Games/en-new/Game9-InstructionPage-Erase.pdf")[Erase instruction page], _Math Fact Fluency_ companion resource (ASCD, 2019).
- #link("https://kcm.nku.edu/mathfactfluency/docs/Games/en/MathFactFluency-Game%209-Erase-teacher.pdf")[Erase teacher page], with the original rules and the deck.
- L. Alcock et al., #link("https://arxiv.org/abs/2011.11767")[Arithmetic Expression Construction], ISAAC 2020.
- J.-M. Alliot, #link("https://arxiv.org/abs/1502.05450")[The (Final) Countdown], 2015.
- M. Mahajan and A. Tawari, #link("https://www.sciencedirect.com/science/article/pii/S0304397517307478")[Sums of read-once formulas: how many summands are necessary?], _Theoretical Computer Science_ 708 (2018) 34–45.
- K. Mahler and J. Popken, On a maximum problem in arithmetic, _Nieuw Archief voor Wiskunde_ 1 (1953); R. K. Guy, Some suspiciously simple sequences, _Amer. Math. Monthly_ 93 (1986), with Selfridge's bound; #link("https://en.wikipedia.org/wiki/Integer_complexity")[Integer complexity] (Wikipedia) and #link("https://oeis.org/A005245")[OEIS A005245].
- #link("https://www.4nums.com/24_game/facts/")[Facts about the 24 game], 4nums.com; the 24-game counts at #link("https://gottfriedville.net/games/24/index.shtml")[gottfriedville.net] and #link("https://puzzletip.com/24-game-solver/")[puzzletip.com]; for cards 1 to 9, #link("http://www.boergens.de/make24/trivia/")[boergens.de], and for cards 1 to 10, #link("https://www.wheels.org/monkeywrench/?p=636")[monkeywrench] (wheels.org).
- #link("https://ja.wikipedia.org/wiki/%E3%83%86%E3%83%B3%E3%83%91%E3%82%BA%E3%83%AB")[#text(lang: "ja")[テンパズル]] (Japanese Wikipedia), with the list of impossible Make 10 puzzles.
- #link("https://mkaz.blog/math/krypto-game-analysis/")[Krypto game analysis], mkaz.blog.
- On the writing: D. E. Knuth, T. Larrabee and P. M. Roberts, #link("https://cs.stanford.edu/~knuth/papers/cs1193.pdf")[_Mathematical Writing_] (1989); P. R. Halmos, _How to Write Mathematics_ (1970); S. Strogatz, Writing about math for the perplexed and the traumatized, _Notices AMS_ 61 (2014); R. E. Schwartz, Communicating mathematics to children, _Notices AMS_ 63 (2016).
]
