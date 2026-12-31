#import "@preview/fletcher:0.5.8" as fletcher: node, edge
#import "@preview/lilaq:0.6.0" as lq

// Every number in this note that a script computes is read from results.json, which report.py
// writes from the study modules. The plot reads turns.csv, which tenzi.py
// writes. The rules, print results, checks and open questions use the README's
// shared sections (from docs/, filled by tools/sync_docs.py), so the note and the README say
// the same. Numbers typed by hand are inputs, steps of hand arithmetic, or the slides' figures.
#import "/tools/shared_docs.typ": shared, fmt
#let R = json("results.json")
#let readme = read("README.md")
#let H = R.harmonic
#let S = R.strategies

// x rounded to d decimals, with trailing zeros: fix(0.12, 3) is "0.120". report.py stores
// floats unrounded, and tests/test_tenzi.py checks that none sits on a rounding tie, where
// Typst (which rounds the shortest decimal form) and Python (the binary value) could differ.
#let fix(x, d) = {
  let s = str(calc.round(x, digits: d))
  if d == 0 { return s }
  let parts = s.split(".")
  let frac = if parts.len() > 1 { parts.at(1) } else { "" }
  parts.at(0) + "." + frac + "0" * (d - frac.len())
}
#let pct(x, d) = fix(x * 100, d) + "%"
// x as $m times 10^e$, with d decimals in m
#let sci(x, d) = {
  let e = calc.floor(calc.log(calc.abs(x), base: 10))
  let m = calc.round(x / calc.pow(10.0, e), digits: d)
  if calc.abs(m) >= 10 { m = m / 10; e = e + 1 }
  $#fix(m, d) times 10^(#str(e))$
}
// "16.564848860842" as 16.564 848 860 842, in groups of three
#let spaced(s) = {
  let (whole, frac) = s.split(".")
  $#(whole + "." + frac.slice(0, 3)) thin #frac.slice(3, 6) thin #frac.slice(6, 9) thin #frac.slice(9, 12)$
}
#import "/tools/editions.typ": phone, visb, fitw, wide, html-css
#context if target() == "html" { html.elem("style", html-css) }
// HTML has no align: keep the content, drop the alignment (CSS centers figures and drawings)
#show align: it => context if target() == "html" { it.body } else { it }

// ---------- look ----------
#set document(title: "How Many Turns Does Tenzi Take?", date: none)
#set page(..if phone { (width: 4.4in, height: 7.6in, margin: (x: 0.32in, top: 0.42in, bottom: 0.55in)) }
  else { (paper: "us-letter", margin: (x: 1.55in, y: 1.1in)) }, numbering: "1")
#set text(font: "New Computer Modern", size: 12pt)
#show math.equation: set text(font: "New Computer Modern Math", weight: 400)
#show math.equation.where(block: false): box
#set par(justify: not phone, leading: 0.6em, spacing: 1em)
#set heading(numbering: "1.")
#show heading: set block(above: 1.4em, below: 0.7em)
#show heading: set text(hyphenate: false)
#show figure.caption: set text(size: 10pt)
#show figure.caption: set par(justify: not phone)
#show link: set text(fill: rgb("#0072B2"))
#show math.equation.where(block: true): it => if phone { fitw(it) } else { it }
// tables with a 1fr column fill the width they get, so lay those out at 4.8in; tables
// of auto columns keep their natural width (up to 7in) and are scaled down whole
#set table(stroke: none)
// the shared table of results (tools/shared_docs.typ) fills the width it gets
#show table: it => if phone and it.at("label", default: none) not in (<shared-table>, <speed-table>, <race-win-table>, <race-rest-table>) {
  let fr = type(it.columns) == array and it.columns.any(c => type(c) == fraction)
  wide(it, w: if fr { 4.8in } else { 7in })
} else { it }

// a table of two long rows; on a phone it is turned into two columns, which fit the page.
// In HTML it scrolls sideways on a narrow screen instead of widening the page.
#let tworow(inset: (x: 4pt, y: 4pt), a, b) = if not phone {
  let t = table(columns: a.len(), align: right, stroke: none, inset: inset,
    table.hline(), ..a, table.hline(stroke: 0.5pt), ..b, table.hline())
  context if target() == "html" { html.elem("div", attrs: (style: "overflow-x: auto"), t) } else { t }
} else {
  block(breakable: false, table(columns: 2, align: right, stroke: none, inset: (x: 10pt, y: 3pt),
    table.hline(), a.first(), b.first(), table.hline(stroke: 0.5pt),
    ..a.slice(1).zip(b.slice(1)).flatten(), table.hline()))
}

// a lead-in sentence and its display, kept on one page (phone pages only)
#let together(body) = if phone { block(breakable: false, body) } else { body }

// ---------- title ----------
#context if target() == "html" {
  html.elem("h1")[How Many Turns Does Tenzi Take?]
} else [
  #align(center)[
    #set par(justify: false)
    #text(17pt, weight: "bold")[How Many Turns Does Tenzi Take?]
  ]
  #v(0.8em)
]

In *Tenzi* the first player to get ten dice alike wins. How many turns does that take?

= Two strategies

#link("https://ilovetenzi.com/rules/")[The manufacturer’s rules] say to choose a number after the first roll and keep collecting it. They do not say whether that number may change.

#shared(readme, "rules")

Switching takes #fix(S.switching.mean, 3) rolls on average. Keeping the first face takes #fix(S.at("fixed face").mean, 3). The saving is only #fix(S.at("fixed face").mean - S.switching.mean, 3) rolls per game. An extra #pct(S.at("fixed face").mean / S.switching.mean - 1, 2) in time per roll cancels it. In @sec-checkrace the fastest rule on average scores below half against a player who never checks, on a clock with constant roll times.

Call the number of dice showing the chosen face the *matched* count, $m$. To understand the small saving, we need the distribution of the number of turns.

= The first roll

The first roll fixes the starting count: the largest number of dice that show the same face. Ten dice on six faces always show some face at least twice. Counting the $6^10$ equally likely rolls exactly gives:

#figure(
  kind: table,  // the table is built inside a context, so its kind must be given
  text(10.5pt, tworow(inset: (x: 4pt, y: 4pt),
    ([count], [2], [3], [4], [5], [6], [7], [8], [9, 10]),
    ([chance], ..range(2, 9).map(m => [#pct(R.first_roll.at(str(m)), 2)]), [\<0.001%]),
  )),
  caption: [The largest count after the first roll. Three of a kind is the usual start. Exact.],
)

Finishing on the first roll needs all ten dice to agree. For one face that happens with chance $1 slash 6^10$, and there are six faces, so the chance is $6 slash 6^10 = 1 slash 6^9$, about one in ten million.

= The fixed-face strategy is a Markov chain

With $m$ dice matched, a turn rerolls the other $10 - m$, and each of them shows the chosen face with chance $1 slash 6$. So the count goes up by a binomial number, $"Bin"(10 - m, 1 slash 6)$, and nothing else about the past matters. The chance that a turn adds nothing is $(5 slash 6)^(10 - m)$, which grows as the game goes on: with nine dice matched, five turns in six are wasted.

#figure(
  alt: "With eight dice matched before the roll, the next count is eight with probability 25/36, nine with probability 10/36, or ten with probability 1/36.",
  visb(fitw(fletcher.diagram(
    spacing: (25mm, 10mm),
    node-stroke: 0.6pt,
    node((0, 1), [8], shape: circle, width: 9mm, name: <before>),
    for (k, probability) in ([$25 slash 36$], [$10 slash 36$], [$1 slash 36$]).enumerate() {
      node((1, k), [#(8 + k)], shape: circle, width: 9mm, name: label("after" + str(k)))
      edge(<before>, label("after" + str(k)), "-|>", label: probability,
        label-side: center, label-pos: 60%, label-fill: white)
    },
    node((0, -0.7), text(10pt)[before the roll], stroke: none),
    node((1, -0.7), text(10pt)[after the roll], stroke: none),
  ))),
  caption: [With eight dice already matched, reroll the other two. Either, both or neither can match.],
) <fig-chain>

From eight matches, exactly one of the two dice matches with chance
$ (1 slash 6)(5 slash 6) + (5 slash 6)(1 slash 6) = 10 slash 36. $
Either die can be the one that matches. Both match with chance $1 slash 36$, so a turn can skip straight from eight to ten.

#block(breakable: false)[
The expected turns still to come, $E_m$, satisfy $E_10 = 0$ and
$ E_m = 1 + sum_(m' > m) P(m -> m') E_(m') + P(m -> m) E_m, $
which can be solved from $m = 9$ downward.
]

At $m = 9$ only one die is rerolled, and it matches with chance $1 slash 6$, so $E_9 = 6$. On average *the last die alone takes six turns*, about two fifths of the whole game.

With eight matches, the recurrence gives $E_8 = (36 + 10 E_9) slash 11 = 96 slash 11$, about #fix(R.turns_left_fixed.at("8"), 2) further turns. Finishing two dice takes less than twice as long as finishing one, because both are rolled together.

= How long a game takes

Following the chain turn by turn gives the exact distribution of the number of turns (@fig-turns). The mean is #fix(S.at("fixed face").mean, 2) turns, the median #S.at("fixed face").median, and the most likely number #S.at("fixed face").mode. The tail is long: #pct(S.at("fixed face").over_30, 1) of games take more than 30 turns.

#figure(
  {
    let rows = csv("turns.csv", row-type: dictionary)
    let xs = rows.map(r => int(r.turns))
    let ys = rows.map(r => float(r.fixed) * 100)
    visb(fitw(lq.diagram(
      width: 11cm, height: 4.5cm,
      xlabel: [turns], ylabel: [chance (%)],
      xlim: (0, 46), ylim: (0, 8),
      lq.bar(xs.slice(0, 45), ys.slice(0, 45), fill: luma(80%), stroke: luma(40%)),
    )))
  },
  caption: [Chance that the fixed-face strategy finishes on each turn, up to 45 turns. The peak is at #S.at("fixed face").mode, the mean at #fix(S.at("fixed face").mean, 2). Exact.],
) <fig-turns>

= Does switching help? <sec-switch>

Keep four sixes and roll five twos and a three. You gain a die by switching. Change the three to a six and the two groups tie.

*When is a look worth the time?* Suppose each roll takes one second, including collecting matches. Pick a largest group on the first roll. After any later roll, you can pay a tenth of a second to inspect the misses. Change faces if you see a larger group. There is no other cost.

After collecting four matches, each of the six remaining dice independently shows one of five other faces. To beat four you need five alike or all six alike. Choose the face, then choose the odd die and its value, or have no odd die. The chance is
$ (5(6 times 4 + 1)) / 5^6 = 1/125. $

Five matches can never be beaten. Two is the fewest possible after the first roll. So there are just three counts at which a look might pay, and eight rules that decide by this count alone.

Each rule costs $R + c S$ seconds for $R$ mean rolls, $S$ mean checks and price $c$. To compute $S$, replace the unit cost in the roll recurrence by the chance of checking on that roll.

#let scans = R.speed.inspections
#figure([
  #table(columns: (auto,auto,auto), align: (left,right,right), inset: (x: 5pt, y: 3pt),
    table.hline(), table.header([Look at], [Mean checks], [Seconds]), table.hline(stroke: .5pt),
    ..("never", "2", "3", "4", "23", "24", "34", "234").map(key => {
      let row = scans.at(key)
      let label = if key == "never" { "Never" } else { key.clusters().join(", ") }
      let cells = (label, fix(row.scans, 3), fix(row.seconds, 3))
      if key == "23" { cells.map(cell => strong(cell)) } else { cells }
    }).flatten(), table.hline())
], caption: [Time per game on the assumed clock. Each rule uses the count after collecting matches.])

#let prices = R.speed.break_even_ms
#together[
*How much is one look worth?* Look once, then stick with your choice. At four matches, 120 outcomes gain one die and five gain two. The mean saving in rolls is
$ (120 (E_4 - E_5) + 5 (E_4 - E_6)) / 5^6. $
That saves *#fix(prices.at("4"), 2) ms* on average. At three matches the saving is *#fix(prices.at("3"), 0) ms*, at two it is *#fix(prices.at("2"), 0) ms*. If a look costs 100 ms, look at two or three.
]

*What if you can look again?* At the first cutoff, two rules tie for fastest. Both look at two and three matches. Only one looks at four. As the price rises, drop four, then three, then two.

Each rule gives a straight line in the price. The tests compare all eight at zero and at each exact cutoff. A line that loses at both ends cannot win between them. Beyond the last cutoff, only “never” has zero slope.

#together[
== Does the fastest rule win? <sec-checkrace>

Suppose you both need twelve rolls. You check once. Your opponent never checks. With one-second rolls, the check turns a tie into a loss, 12.1 seconds to 12.

Now flip a fair coin for each roll, independently for both players. Heads takes 0.9 seconds and tails takes 1.1. The mean time for every rule stays the same. Does the winner change?

#let pair = R.speed.inspection_races
#figure(table(columns: 3, align: (left,right,right), inset: (x: 5pt, y: 4pt),
  table.hline(),table.header([Look at], [Fixed], [Coin flip]), table.hline(stroke: .5pt),
  ..(("never", "Never"), ("2", "2"), ("23", "2, 3")).map(((k, name)) => {
    let a = pct(pair.fixed.at(k).score, 3)
    let b = pct(pair.varying.at(k).score, 3)
    (name, if k == "2" {strong(a)} else {a}, if k == "23" {strong(b)} else {b})
  }).flatten(), table.hline()), caption: [Race score against a player who never checks. A tie counts as half. Both players start with a largest group.])

Among these eight count-only rules, *look at two* on the fixed clock and *look at two or three* on the coin clock. Checking at two or three is fastest on average on both. But now suppose you both roll twelve times and you get one more fast roll. You gain 0.2 seconds. Even after paying for a check, you win by 0.1.

Count paths by matches and tenths of a second elapsed. Each roll adds 10 ticks, or 9 or 11 on the coin clock. A check adds one. Pair the two finish times independently. Through #pair.turns rolls per player, at most four races in a hundred million fall outside the count for any rule.
]

= Naming the face first <sec-named>

Some players name the face before the first roll. Then each die is on its own: it needs a geometric number of rolls, with chance $1 slash 6$ each time, and the game lasts as long as the slowest of the ten. With $q = 5 slash 6$,
$ P(T > k) = 1 - (1 - q^k)^10 = sum_(j=1)^10 (-1)^(j+1) binom(10, j) q^(j k), $
and summing over $k$ gives the mean,
$ E[T] = sum_(k >= 0) P(T > k) = sum_(j=1)^10 (-1)^(j+1) binom(10, j) / (1 - q^j) = #fix(S.at("target first").mean, 3) "turns," $
with standard deviation #fix(S.at("target first").sd, 3). The chain started from no matched dice gives the same mean exactly. Choosing the face after the first roll is worth #fix(S.at("target first").mean - S.at("fixed face").mean, 1) turns.

Bacinski and Pennings @slides play this way and report a mean of 15.565 with standard deviation 6.834. Their mean is the exact one less one: their table of finishing times puts, beside each roll $k$, the exact chance of finishing on roll $k + 1$, to within 0.0006. Their state vectors do count the first roll: $S_4$ gives #fix(R.target_first_shifted.done_by_4, 4) for ten matched dice, which is $P(T <= 4)$, and $S_20 - S_19 = #fix(R.target_first_shifted.on_20, 4) = P(T = 20)$. A shift changes the mean but not the spread, so their standard deviation is exact.

= Why the harmonic formula comes so close <sec-harmonic>

The alternating sum hides a much simpler answer. Let $H_n$ be the $n$th harmonic number, $1 + 1 slash 2 + dots.c + 1 slash n$, and let $lambda = ln(6 slash 5) approx #fix(H.rate, 4)$. Then
$ H_10 / lambda + 1 / 2 = #spaced(H.approx_10), $
while the exact mean is #spaced(H.exact_10). The two differ by #sci(H.gap_10, 2). With one die the same formula gives #fix(H.one_die, 3) against the exact 6, and with twenty dice it is off by #sci(H.table.at("20").at(1), 1). Why do ten alternating terms, most of them in the hundreds, collapse to a harmonic number, and what is the small remainder?

*Each die is a clock rounded up.* Give a die a continuous waiting time $X$ with $P(X > x) = e^(-lambda x) = (5 slash 6)^x$, an exponential time. Rounding it up to the next whole number, $ceil(X)$, gives $P(ceil(X) > k) = P(X > k) = (5 slash 6)^k$, the law of the die's geometric wait. So we may let each die be matched on roll $ceil(X)$. Rounding up and taking the largest commute, so the game lasts $T = ceil(M)$, where $M$ is the largest of the ten exponential times.

*The largest time averages $H_n slash lambda$.* Of $n$ independent exponential times, the first ends after an exponential time with rate $n lambda$. The other $n - 1$ forget how long they have run, so the next gap is exponential with rate $(n - 1) lambda$, and so on down to rate $lambda$ (Rényi's representation). The gaps are independent, and their means add up to $E[M] = H_n slash lambda$.

*Rounding up adds about a half.* Rounding up adds $1 - {M}$, where ${M} = M - floor(M)$ is the fractional part of $M$. If ${M}$ were spread evenly over $[0, 1)$, rounding would add exactly $1 slash 2$ on average. The remainder is therefore $1 slash 2 - E[{M}]$, which depends only on the mean of the fractional part. A small remainder alone does not establish that the fractional part is nearly uniform.

For a real number $s$, write $phi(s) = E[e^(i s M)]$ for the characteristic function of $M$. Fourier series turn the unevenness of ${M}$ into values of $phi$.

#block(width: 100%, inset: (y: 2pt))[
  *Proposition.* Let $T$ be the largest of $n >= 1$ independent waits, each geometric on $1, 2, dots$ with success chance $0 < p < 1$, and let $lambda = -ln(1 - p)$. Then
  $ E[T] = H_n / lambda + 1 / 2 + sum_(k != 0) phi(2 pi k) / (2 pi i k), quad phi(s) = product_(j = 1)^n (j lambda) / (j lambda - i s). $
]

At $p = 1$, every wait is 1, so $T = 1$. At $p = 0$, no trial succeeds, so the waiting time is infinite. The formula applies only for $0 < p < 1$.

_Proof._ A single exponential gap with rate $j lambda$ has characteristic function $j lambda slash (j lambda - i s)$, and the gaps are independent, so their product is $phi$. The sawtooth ${x} - 1 slash 2$ has the Fourier series $-sum_(k != 0) e^(2 pi i k x) slash (2 pi i k)$. Its symmetric partial sums are bounded, and they converge to the sawtooth at every $x$ that is not a whole number. The time $M$ has a density, so it is a whole number with chance zero. Taking expectations term by term (bounded convergence) gives $E[{M}] = 1 slash 2 - sum_(k != 0) phi(2 pi k) slash (2 pi i k)$. Then $E[T] = E[M] + 1 - E[{M}]$ gives the formula. #h(1fr)$qed$

The terms for $k$ and $-k$ are complex conjugates. Together they have size at most
$ 2 / (lambda y_k) product_(j = 1)^n (1 + y_k^2 / j^2)^(-1 slash 2), quad y_k = (2 pi k) / lambda approx #fix(H.y, 2) k. $
Each die multiplies the bound by $j slash sqrt(j^2 + y_k^2)$, which is at most #fix(H.largest_factor, 2) when $j <= 10$. Summing these bounds controls the error in using one half for the expected rounding correction. For ten dice the terms with $k = plus.minus 1$ come to #sci(H.size_k1, 3), nearly all of the remainder, and those with $k = plus.minus 2$ come to #sci(H.size_k2, 1). `maximum.py` adds the first 200 pairs in 60-digit arithmetic. For 10, 20 and 50 dice the sum agrees with the exact remainder to 30 digits or more (@tab-harmonic).

#figure(
  text(10.5pt, table(
    columns: 4, align: (right, right, right, right), stroke: none, inset: (x: 6pt, y: 3.5pt),
    table.hline(),
    table.header([dice $n$], [exact mean], [exact $-$ formula], [terms $k = plus.minus 1$]),
    table.hline(stroke: 0.5pt),
    ..(1, 2, 3, 5, 10, 20, 100).map(n => {
      let (mean, gap, term) = H.table.at(str(n))
      ([#n], [#fix(mean, 6)], sci(gap, 1), sci(term, 1))
    }).flatten(),
    table.hline(),
  )),
  caption: [The exact mean with the face named first, its difference from $H_n slash lambda + 1 slash 2$, and the two Fourier terms with $k = plus.minus 1$. The sign changes because the angle of $phi(2 pi)$ turns as dice are added. Exact, and 60-digit arithmetic.],
) <tab-harmonic>

The remainder does not shrink forever. As $n$ grows, the product of the factors $(1 + y^2 slash j^2)^(-1 slash 2)$ converges to $sqrt(pi y slash sinh(pi y))$, by Euler's product for the sine at an imaginary point. So the size of the terms with $k = plus.minus 1$ tends to $(2 slash lambda) |Gamma(i y_1)| approx #sci(H.wobble, 2)$. Their angle keeps turning with $log n$, and the remainder settles into a wobble that repeats each time $n$ is multiplied by $6 slash 5$. Szpankowski and Rego found this wobble, with an error term of order $1 slash n$, as quoted by Eisenberg @eisenberg. He points out that for moderate $n$ that error term, not the wobble, sets the size of the remainder, and he studies it with the same Fourier analysis of ${M}$ used here. The terms here reach within a factor of 2 of the wobble's size only from #H.dice_for_wobble dice on. At ten dice the remainder is $10^#calc.floor(calc.log(H.gap_over_wobble, base: 10))$ times larger than the wobble. Rice's method, which writes the alternating sum as a contour integral, gives the same identity: the pole at 0 gives $H_n slash lambda + 1 slash 2$, and the poles at $2 pi i k slash lambda$ give the Fourier terms.

= The race

The manufacturer starts players together on the first roll, then lets each roll at their own speed. For this calculation, suppose all $n$ players roll together every time. The game ends on the first turn on which someone finishes. If one player is still going after turn $t$ with chance $S(t)$, the first finish comes on turn $t$ with chance $S(t-1)^n - S(t)^n$. Taking away the chance that exactly one player finishes then gives the chance of a tie. The chain also gives the chance of nine matched dice after each turn, and from it the expected number of players left one die short when the game ends (@tab-race).

#let race-rows = ((2, "13.0", "0.53"), (3, "11.4", "0.91"), (4, "10.6", "1.21"), (6, "9.6", "1.71"),
  (10, "8.5", "2.37"), (20, "7.4", "3.58"), (30, "6.8", "4.36"))
#if phone {
  // Keep both comparisons at reading size; each uses the same recorded rows.
  set par(justify: false)
  set text(size: 10.5pt)
  [#figure(
    [#table(columns: (0.65fr, 1fr, 0.8fr, 1fr), align: right, inset: (x: 3pt, y: 4pt),
      table.hline(), table.header([Players], [Named first], [Slides], [Switching]), table.hline(stroke: 0.5pt),
      ..race-rows.map(((n, turn, left)) => {
        let (win, tie, one) = R.race.at("target first").at(str(n))
        ([#n], [#fix(win, 2)], [#turn], [#fix(R.race.switching.at(str(n)).at(0), 2)])
      }).flatten(), table.hline()) <race-win-table>],
    caption: [Mean winning turn when players roll together every time. The slides @slides count the first roll here and label rows by the number of other players.]) <tab-race>]
  figure(
    [#table(columns: (0.65fr, 0.8fr, 1.3fr, 0.7fr), align: right, inset: (x: 3pt, y: 4pt),
      table.hline(), table.header([Players], [P(tie)], [One die left], [Slides]), table.hline(stroke: 0.5pt),
      ..race-rows.map(((n, turn, left)) => {
        let (win, tie, one) = R.race.at("target first").at(str(n))
        ([#n], [#fix(tie, 3)], [#fix(one, 2)], [#left])
      }).flatten(), table.hline()) <race-rest-table>],
    caption: [Named-face races. “One die left” is the mean number of players with nine matches when the race ends. The slides divide their share by all players, including the winner. Both tables sum through #R.race_turns turns. The omitted chance is below $10^(-14)$.])
} else [
#figure(
  placement: auto,
  text(10.5pt, table(
    columns: 7, align: right, stroke: none, inset: (x: if phone { 2pt } else { 5pt }, y: 3.5pt),
    table.hline(),
    table.header([players], [winning turn], [slides], [P(tie)], [one die left], [slides], [switching]),
    table.hline(stroke: 0.5pt),
    // the slides' columns are their figures, cited; every other column is from results.json
    ..race-rows.map(((n, turn, left)) => {
      let (win, tie, one) = R.race.at("target first").at(str(n))
      ([#n], [#fix(win, 2)], [#turn], [#fix(tie, 3)], [#fix(one, 2)], [#left], [#fix(R.race.switching.at(str(n)).at(0), 2)])
    }).flatten(),
    table.hline(),
  )),
  caption: [A race in which the face is named first, exact, against the slides @slides, and the mean winning turn when every player switches, which comes about one turn sooner. The slides label each row with the number of other players. Their race means count the first roll, unlike their single-player mean, and their share of players with one die left divides by everyone, winner included. The sums stop at #R.race_turns turns, where the chance of a longer game is below $10^(-14)$.],
) <tab-race>
]

#let RS = R.race_simulated.at("target first")
#let R4 = R.race.at("target first").at("4")
The slides' figures differ from the exact ones by up to 0.1 turns and 0.05 players, as a simulation would. A seeded simulation of #fmt(R.race_simulated.races) races of four players gives $#fix(RS.turn.at(0), 3) plus.minus #fix(RS.turn.at(1), 3)$, $#fix(RS.tie.at(0), 3) plus.minus #fix(RS.tie.at(1), 3)$ and $#fix(RS.one_left.at(0), 3) plus.minus #fix(RS.one_left.at(1), 3)$, against the exact #fix(R4.at(0), 3), #fix(R4.at(1), 3) and #fix(R4.at(2), 3).

== The speed advantage depends on the clock

Suppose both players name a face before starting. Each roll takes exactly one second for your opponent and $1/r$ seconds for you. You both begin at time zero. Let $T$ and $U$ be the independent numbers of rolls you need. You win outright when $T/r<U$.

At equal speed, the probability of a tie is $q=sum_(t>=1) P(T=t)^2$. If ties count half, each player has a one-half chance. Now become arbitrarily slightly faster. Every formerly tied pair of roll counts becomes your win. Each pair with different counts keeps its order once the speed change is small enough. The limiting chance is $(1+q)/2$. Approaching equal speed from below gives $(1-q)/2$.

#let speed = R.speed.strategies.at("target first")
Here $q$ is #fix(speed.rates.at("1").tie, 7). The limits are #pct(speed.left_limit, 4) and #pct(speed.right_limit, 4), around the tie-adjusted value of 50%. The gain from equal speed to just faster is half the jump, about #fix(100 * speed.half_jump, 3) percentage points. The full jump is the tie probability, exactly as the slides @slides state.

More generally, at a reduced rational speed $r=a/b$, ties have $T=a k$ and $U=b k$. The jump is
$ sum_(k>=1) P(T=a k)P(U=b k). $
At irrational ratios no pair of integer roll counts ties. To justify taking the limit through the infinite sum, first keep finitely many outcomes. Their comparisons settle, and the discarded tail bounds the remaining change.

#figure([#set par(justify: false)
#table(columns: (1fr, 1fr, 1fr), inset: (x: 4pt, y: 4pt),
  table.hline(), table.header([Speed gain], [Win outright], [Half credit for ties]), table.hline(stroke: 0.5pt),
  ..(("0%", "1"), ("0.1%", "1001/1000"), ("1%", "101/100"), ("10%", "11/10")).map(((label, key)) => {
    let row = speed.rates.at(key)
    (label, [#pct(row.win, 4)], [#pct(row.half_credit, 4)])
  }).flatten(), table.hline()) <speed-table>],
  caption: [Independent named-face games on constant clocks. Exact rational sums through #R.speed.turns rolls. Omitted outcomes have probability below $3 times 10^(-15)$.])

Do these jumps describe human players? Give each player even a small independent continuous timing offset. Completion-time differences then have no point mass at zero, so the winning chance is continuous at equal speeds. The jump disappears.

Suppose both players need $t$ rolls, with independent uniform offsets between 0 and $h>0$ seconds. Your speed saves $delta=t(1-1/r)$ seconds. For $0<=delta<=h$, the square of possible offsets gives winning chance $1/2+delta/h-delta^2/(2h^2)$. It approaches one-half as the speed advantage vanishes. Set $h$ to zero first and any positive advantage wins. Those limits disagree. The practical prediction needs measured timing.

= The best strategy <sec-best>

Is there anything better than switching? After a roll, all that matters is how many dice show each face, such as $(4, 3, 2, 1)$. The player keeps some dice and rerolls the rest, and each roll costs a turn. This is a Markov decision process with #R.optimal.kinds_of_roll kinds of roll, small enough to solve with exact fractions. Policy iteration starts from switching and stops at once: no keep improves on it. That holds when the kept dice must share one face, with changes of face allowed, and also when any dice may be kept. So #fix(R.optimal.mean, 4) turns is the best possible mean.

#together[
After keeping $k$ dice of one face, the expected turns still to come are

#align(center, text(10.5pt, tworow(inset: (x: 4pt, y: 3.5pt),
  ([$k$], [0, 1], [2], [3], [4], [5], [6], [7], [8], [9]),
  ([turns], ..range(1, 10).map(k => [#fix(R.optimal.after_keeping.at(str(k)), 2)])),
)))
]

These fall as $k$ grows, so keeping more is always better, and every other keep loses at least #fix(R.optimal.margin.at("any dice"), 2) turns. One kept die is worth nothing: since faces are interchangeable, it is as good as rolling it. On small games, up to four dice on three faces, the method agrees with value iteration over every ordered roll and every subset of dice to keep.

= Is switching also best in a race? <sec-deadline>

A race rewards finishing before the others, not finishing in few turns on average. A strategy with a slightly larger mean could still finish by turn 10 more often. So fix a deadline $t$ and ask for the largest chance of being done by turn $t$. *Switching gives the best chance at every deadline.* The proof for the one-face model allows changes of face and works for any number of independent fair dice with the same number of faces.

== One face

Suppose you keep $j$ dice showing A. Would keeping one more A help? Roll all the remaining dice except one. Compare setting that last die to A with setting it to some other face B. Fix a target $r$ for the size of the largest group.

An A succeeds where a B fails precisely when A has $x = r - 1$ dice, B has $y < x$, and all other groups have fewer than $r$ dice. Swapping the total counts of A and B gives the opposite case. Which is more likely?

Of the $x$ dice showing A, $j$ were kept. If $y < j$, the swapped case is impossible. Otherwise, with the other counts fixed, the multinomial probabilities are proportional to
$ 1 / ((x-j)! y!) quad "and" quad 1 / ((y-j)! x!). $
The first is at least as likely, since $x! / (x-j)! >= y! / (y-j)!$. So setting the die to A is at least as good as setting it to any B. Averaging over its faces shows that keeping the extra A is at least as good as rolling it.

This works for every target $r$, hence for every increasing payoff on the largest group. Such a payoff is its initial value plus a sum of target indicators weighted by its successive increases. With no rolls left the payoff is the indicator that all dice match. If the best chance with one fewer roll left is increasing in the largest group, the comparison says to keep the whole largest group. The resulting chance is again increasing in its size. This proves the claim by induction, including ties.

== Several faces

Allowing mixed keeps changes the argument. With ten six-sided dice, keeping two triples gives a better chance of reaching four on the next roll than keeping one triple. Finishing requires ten, though, and the following smaller class of payoffs suffices.

For $j = 0, dots, 9$ let $h_j (m) = max(m-j, 0)$, where $m$ is the largest group. For example, $h_2$ gives payoffs 0, 0, 1 and 2 to groups of sizes 1, 2, 3 and 4. Every increasing convex payoff on $0, dots, 10$ is a constant plus a nonnegative combination of these functions. The first coefficient is the first increase in the payoff, and the rest are the changes in successive increases. The payoff with no rolls left is $h_9$.

For each $h_j$, `optimal.py` averages the payoff after the next roll using exact fractions. Call the average $F_j (k)$ when keeping $k$ dice of one face, including $k=0$ for a fresh roll and $k=10$ for a finished game. The check gives two facts.

+ For each $j$, the successive differences of $F_j$ are nonnegative and nondecreasing.
+ For every keep with largest group $k$, the average is at most $F_j (k)$. The check covers all #R.deadline.certificate.keeps ways of keeping fewer than ten dice, up to renaming faces.

Both facts carry over to every increasing convex payoff by addition. If the largest group on the table is $m$, any keep has $k <= m$. Keeping all $m$ matches therefore maximizes the average, and the result is again increasing and convex in $m$. Induction now covers every deadline under this rule too.

== When two faces help

#shared(readme, "mixed")

== The eight-sided proof <sec-eight>

The mean largest group is an increasing convex payoff, so the second inequality above fails with eight faces. We can prove optimality using only payoffs that arise after another roll. The proof uses finite exact checks followed by induction on the rolls remaining.

For a payoff $f$ on largest group sizes, write $(P f)(m)$ for its expected value after keeping $m$ matching dice and rerolling the rest. Write $Q_a f$ for its expected value after a particular keep $a$. A pure keep of $k$ matching dice is denoted by $(k)$, with $k=0$ meaning a fresh roll. As before, the completion payoff is $b = h_9$ and a completed game stays completed.

With ten eight-sided dice, `optimal.py` checks three facts using exact fractions.

+ Each $P h_j$ is increasing and convex. The same holds for every nonnegative weighted sum of these functions.
+ For each keep $a$ whose largest group has size $k$, $Q_((k)) b >= Q_a b$. These are the #R.mixed.eight_sided.certificate.last_roll_checks comparisons for the last roll.
+ For each such keep and each hinge, $Q_((k)) P h_j >= Q_a P h_j$. These are the #R.mixed.eight_sided.certificate.action_checks comparisons for two rolls.

Keeping all ten dice when they do not match wastes a roll and cannot improve the chance of meeting a deadline. All other keeps occur among the #R.mixed.eight_sided.certificate.keeps checked cases, including keeping nothing.

Suppose switching is optimal with fewer than $t$ rolls left. For $t >= 2$, its continuation payoff is $P^(t-1)b = P(P^(t-2)b)$. The inner payoff is increasing and convex, so expand it in nonnegative hinges and apply the third fact. Retaining the largest group in $a$ does at least as well as $a$. Retaining the largest group on the table does at least as well again, by the first fact. The second fact starts the induction at one roll. Thus switching is optimal for every deadline. #h(1fr)$qed$

The arithmetic is checked a second way in `tests/test_tenzi_mixed.py`. That program rolls one fresh die at a time, grouping faces with equal counts. It uses neither multinomial coefficients nor the solver's enumeration of compositions. Every resulting distribution agrees exactly with the one used in the proof.

== A direct check

A separate program checks one deadline at a time. Let $V_0("roll")$ be 1 if all ten dice match and 0 otherwise, and let $V_s ("roll")$ be the largest, over the keeps allowed after the roll, of $sum P("keep" -> "next") V_(s - 1)("next")$. The best chance of being done by turn $t$ is then the average of $V_(t - 1)$ over the first roll. The values are whole numbers divided by $6^(10 s)$, so `optimal.py` computes them exactly with whole numbers, for each $s$ tested and every one of the #R.optimal.kinds_of_roll kinds of unfinished roll.

The program agrees with switching under both rules through turn #R.deadline.last, when the chance of still rolling first falls below $10^(-12)$. The best chance of being done by turn 5, 10, 14, 20 and 30 is #("5", "10", "14", "20", "30").map(t => fix(R.deadline.chances.at(t), 4)).join(", ", last: " and "), and these are the switching strategy's own chances. On small games, up to four dice on three faces, the program agrees with value iteration over every ordered roll and every subset of dice to keep. In every game of two to six dice on two to six faces, switching is again best through the last deadline checked for that game.

For the nine- and ten-sided examples, `mixed.py` evaluates switching while checking every competing keep at every preceding horizon. It stops at the first strict improvement. Its next-roll continuation is therefore optimal. Tests compare that first exception with the full optimizer above, which chooses again among all keeps after each possible roll. Both methods find the displayed two-pair exception.

== Back to the race

To win a lockstep race outright, you have to finish before the first opponent does. Suppose the opponents roll independently of you and make their choices without using your dice. Fix their rolls and choices. If the first opponent finishes on turn $tau$, your deadline is $tau - 1$. If a tie counts as a win, your deadline is $tau$. Switching meets either deadline as often as any strategy can, even one that watches the opponents. Giving half credit for a tie averages the two chances. Averaging over the opponents’ finishing times preserves the result.

= Checks

#figure(
  table(
    columns: 3, align: (left, right, right), stroke: none,
    table.hline(),
    [strategy], [exact mean], [simulated mean (95% interval)],
    table.hline(stroke: 0.5pt),
    ..(("face named first", "target first"), ("fixed face", "fixed face"), ("switching", "switching")).map(((label, name)) => {
      let (m, h) = R.simulated.at(name)
      ([#label], [#fix(S.at(name).mean, 3)], [#fix(m, 3) ± #fix(h, 3)])
    }).flatten(),
    table.hline(),
  ),
  caption: [Mean rolls per game. The simulations use seeds #("target first", "fixed face", "switching").map(n => str(R.simulated.seeds.at(n))).join(", ", last: " and ") respectively.],
) <tab-checks>

#shared(readme, "checks")

#if not phone [
#figure(
  kind: table,
  caption: [The results and how each is known. Exact unless marked.],
  [
    #show table.cell.where(y: 0): set text(weight: "semibold")
    #show table: set par(justify: false)
    #set table.cell(breakable: false)
    #set table(inset: (x: 5pt, y: 2pt))
    #text(size: 10pt, shared(readme, "results", columns: (1fr, 1.1fr, 1.2fr)))
  ],
) <tab-results>
]

#if phone { pagebreak(weak: true) }
= Questions left open

#shared(readme, "open")

#if phone {
  set text(size: 10.5pt)
  set par(leading: 0.4em, spacing: 0.6em)
  bibliography("tenzi.yml", style: "ieee")
} else { bibliography("tenzi.yml", style: "ieee") }
