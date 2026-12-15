#import "/tools/editions.typ": phone, visb, fitw, html-css
#context if target() == "html" { html.elem("style", html-css) }
// HTML has no align: keep the content, drop the alignment (CSS centers figures and drawings)
#show align: it => context if target() == "html" { it.body } else { it }

// ---------- look ----------
#set document(title: "Can You Slap Your Way Out?", date: none)
#set page(..if phone { (width: 4.4in, height: 7.6in, margin: (x: 0.32in, top: 0.42in, bottom: 0.55in)) }
  else { (paper: "us-letter", margin: (x: 1.55in, y: 1.1in)) }, numbering: "1")
#set text(font: "New Computer Modern", size: 12pt)
#show math.equation: set text(font: "New Computer Modern Math", weight: 400)
#show math.equation.where(block: false): box
#set par(justify: true, leading: 0.5em, spacing: 0.8em)
#set heading(numbering: "1.")
#show heading: set block(above: 1.4em, below: 0.7em)
#show heading: set text(hyphenate: false)
#show figure.caption: set text(size: 10pt)
#show figure.caption: set par(justify: not phone)
#show link: set text(fill: rgb("#0072B2"))
#show math.equation.where(block: true): it => if phone { fitw(it) } else { it }
#set table(stroke: none)
#let R = json("paper.json")
#let card(x) = box(width: 0.31in, height: 0.43in, stroke: 0.6pt, radius: 3pt,
  fill: if x == [J] { rgb("#edf2f7") } else { white }, align(center + horizon, x))
#let hand(..xs) = stack(dir: ltr, spacing: 3pt, ..xs.pos().map(card))
#let ratio(s) = {
  let parts = s.split("/")
  if parts.len() == 2 { $frac(#parts.at(0), #parts.at(1))$ } else { s }
}
#context if target() == "html" { html.elem("h1")[Can You Slap Your Way Out?] } else { align(center, text(18pt, weight: "bold")[Can You Slap Your Way Out?]) }
#align(center)[Two small Egyptian Ratscrew experiments]

Give yourself these five cards and your opponent these four, with the top card on the left. You lead. Slap every pair or sandwich and keep playing. Can either of you collect the other player's hand?

#figure(visb(grid(columns: (auto, auto), column-gutter: 12pt, row-gutter: 8pt,
  [You], hand([J], [2], [4], [6], [7]),
  [Opponent], hand([2], [3], [5], [J]))),
  caption: [A nine-card challenge. Either player may take any slap.])

Perhaps you need to be quicker. Perhaps someone needs to miss a slap. The surprising answer is that *even winning every slap will not finish this deal*, under the rules below. A two-case calculation explains why.

A second experiment asks a different question. Suppose half the games still going disappear every six cards. Does that give each next card roughly the same chance to end the game? Six cards are enough to show why that inference fails.

= Agree on the rules

Players normally alternate laying their top card. A jack gives the opponent one chance to lay a royal, a queen two, a king three and an ace four. A royal laid in reply starts a new challenge in the other direction. If the reply fails, the challenger takes the pile and leads.

A *pair* means the last two cards have the same rank. A *sandwich* means the last three have equal outside ranks. Either player may slap these, even while answering a royal. Slapping takes precedence over collecting a failed challenge.

#figure(image("figures/slaps.svg", width: if phone { 85% } else { 70% }),
  caption: [Only the top of the pile matters. Cards run from bottom to top, left to right.])

The winner puts the pile under their hand *in the order the cards were laid*, bottom of pile first. That player leads again. An empty-handed player may still win a slap. The game ends when only one hand remains and no challenge is open. Some cards can still be on the table at that moment. There are no penalties, missed slaps or extra slap patterns in these experiments.

Pile order and slap patterns are part of the mathematics. Change either and the answer may change. The rules used here select pairs and sandwiches from the larger collection of house rules described by #link("https://bicyclecards.com/how-to-play/egyptian-rat-screw")[Bicycle].

= Pause at the first sandwich

In the nine-card deal, the first fifteen cards laid are

#align(center)[`J 2 | 2 3 4 5 6 J 7 | 2 J 3 | 2 4 2`.]

Each bar marks a pile collected after a failed royal challenge. Pause before anyone takes the final sandwich. One player has `J 3`, the other `5 6 J 7`, and the pile is `2 4 2`.

Call the four distinct ordinary ranks $a,b,c,d$. The position then has this shape.

#figure(visb(grid(columns: (auto, auto), column-gutter: 12pt, row-gutter: 8pt,
  [Short hand], hand([J], [$a$]),
  [Long hand], hand([$b$], [$c$], [J], [$d$]),
  [Pile], hand([2], [4], [2]))),
  caption: [Here $(a,b,c,d)=(3,5,6,7)$. Neither hand is empty. The sandwich is waiting to be claimed.])

There are only two choices. Follow each until the next slappable pile. Count newly laid cards after taking this sandwich, including the card that makes the next one.

#figure(table(columns: (auto, auto, auto), inset: (x: 5pt, y: 6pt),
  table.header([Slap winner], [Old short hand], [Old long hand]),
  table.hline(),
  [Short, 35 cards later], [$b c J d$], [$J a$],
  [Long, 57 cards later], [$a b J c$], [$J d$],
  table.hline()),
  caption: [Both routes return to the pile $2,4,2$. There is no earlier slap or ending along either route.])

In the first row, swap the players' roles. You have exactly the same short hand, long hand and pile as before. In the second, swap the roles and rename the ordinary ranks
$ (a',b',c',d')=(d,a,b,c). $
Again you have the same shape.

Why is renaming legitimate? These ranks never issue challenges. Their only role in a slap is to match another rank, and $a,b,c,d$ are distinct from one another, from 2 and from 4. Renaming preserves every comparison the rules make.

This gives an induction. At every slap the position has this shape. Either choice leads, without an ending, to another slap with this shape. The players may alternate winners, toss coins, or give every pile to the same person. None of those schedules escapes. The finite premise is the two rows of the table. The conclusion covers infinitely many choices.

== Try checking a row

For the actual ranks in the opening deal, the next cards are as follows. Groups of five help you keep your place and do not mark tricks.

// Use the same two lines the replay tests feed to the rules engine.
#let trace(winner) = {
  let label = winner + " wins"
  let row = read("nine-cards.md").split("\n").find(s => s.starts-with(label))
  let groups = row.slice(label.len()).trim().split(" ")
  block(breakable: false)[
    *#winner hand wins.*
    #for i in range(0, groups.len(), step: 4) {
      par(raw(groups.slice(i, calc.min(i + 4, groups.len())).join(" ")))
    }
  ]
}
#trace("Short")
#trace("Long")

Replay either with nine cards. The final `2` makes the next sandwich. These sequences come from `nine-cards.md`. The tests check each intermediate card and the returned hands.

= Speed changes the rhythm

At each return, the old short hand becomes the long hand, regardless of who wins the slap. This makes two seemingly similar policies very different.

Always award the slap to the short hand. Each gap is 35 cards. Always award it to the long hand. Each gap is 57 cards. *Both policies give each player exactly half the slaps.* The share won by each player cannot tell you the pace of play. You also need to know which positions they win from.

Now give one fixed player every slap. That player alternates between short and long, so the gaps alternate between 35 and 57. The mean gap is 46 cards. More generally, if that player wins each slap independently with a fixed chance $p$, the chances of a 35-card gap over consecutive returns are $p$ and $1-p$. The expected total for the two gaps is
$ (35p+57(1-p))+(35(1-p)+57p)=92. $
The expected average remains 46 cards, even at $p=0$ or $p=1$.

This is a limit of the usual model of slap skill. A fixed winning share can describe speed, but it omits a player's ability to exploit the current position. Here that omission changes the rhythm. Neither version of skill changes the impossibility of finishing.

== One house rule breaks the proof

Also allow slaps on four ascending or descending consecutive ranks. The opening now offers a slap at card 6, on `2 3 4 5`. If the original leader wins this slap and the next one, on a pair of jacks at card 12, the opponent is empty after card 14.

The new rule distinguishes the numbers' order. Our arbitrary renaming of $a,b,c,d$ no longer preserves the rules. This is a concrete escape from the trap, and a reason to attach the house rules to the theorem. Under a convention that requires taking every card, one further card makes a sandwich and collects the last pile at card 15.

= Half every six cards

Put away the nine-card deal. Use the six cards `2 2 3 3 J Q`. Shuffle uniformly and deal alternating cards, three to each player. The first player leads, and each slap goes to either player with probability one half, independently. Count time in cards laid.

Let $T$ be the number of cards until the game ends and let
$ S_t=Pr(T>t). $
After card 19, survival halves every six cards, exactly. In particular,
$ S_19=#ratio(R.survival_at_19), quad S_25=#ratio(R.survival_at_25). $

Here is what happens *within* those six cards. Each entry is the chance that the numbered card ends a game, given that it was still going before that card.

#figure(table(columns: (auto, auto, auto, auto, auto, auto), align: center,
  inset: (x: 6pt, y: 6pt),
  table.header(..R.cards.map(x => [#x])), table.hline(),
  ..R.hazards.map(ratio), table.hline()),
  caption: [The six-card rhythm repeats forever. Card 21 cannot end a surviving game. Card 23 ends one in five.])

For example, conditional on reaching that point, card 100 has zero chance to end the game. Card 101 has chance one fifth. The game never forgets which part of the six-card rhythm it occupies.

Multiplying the six chances of continuing gives
$ frac(15,19) times 1 times 1 times frac(4,5) times frac(7,8) times frac(19,21)=frac(1,2). $
Halving over the whole block is compatible with strongly unequal risks inside it. Replacing the six entries by the constant $1-2^(-1/6)$, about 11%, would preserve the block's halving but answer the next-card question incorrectly.

== Why the repetition is exact

Record a position using both ordered hands, the ordered pile, whose turn it is, who issued the outstanding challenge, and how many replies remain. A position contains everything the rules need for the next step.

Exact enumeration finds #R.reachable_positions reachable positions from the #R.labeled_orders equally likely labeled orders of this six-card deck. Duplicate ranks make some orders identical, so their probabilities are added. The calculation propagates rational probability masses through the positions, splitting each slappable transition equally.

Write $q_t$ for the vector of *unconditional* masses in unfinished positions after $t$ cards. The key finite check is stronger than a pair of matching survival totals. At card 19 only #R.live_positions_at_19 positions have positive mass, and the calculation verifies, position by position,
$ q_25=frac(1,2)q_19. $

Each later card applies the same linear transition rule. Applying that rule repeatedly proves $q_(t+6)=q_t/2$ for every $t>=19$. Summing the vector proves the survival relation. Dividing adjacent totals proves the repeating next-card risks. The exact enumeration is the computer-checked premise. The extension to arbitrarily late times is this short argument.

= What this does and does not settle

Neither small deck answers whether a full 52-card deck can enter an inescapable trap under these slap rules.

The notebook simulates duration and winning chances for larger decks. Failure to observe a trap does not exclude a rare route into one. A stable ending rate pooled over many cards may conceal a periodic pattern like the six-card one.

There is a useful general theorem when all slap shares are fixed and positive. If every reachable unfinished position has some route to an ending, the game ends with probability one. There are finitely many positions. Choose one finishing route from each, let $L$ be their maximum length, and let $epsilon>0$ be the smallest probability of following one. Whatever the current position, the chance of surviving another $L$ cards is at most $1-epsilon$. Thus survival after $k L$ cards is at most $(1-epsilon)^k$.

This proves a geometric *upper bound*. It supplies neither the true rate nor constant next-card odds. The difficult premise for a full deck is still to rule out positions from which no ending can be reached.

= Reproduce and challenge

The module `egyptian_ratscrew.paper` writes `paper.json` using exact fractions. The paper reads its six-card counts and probabilities from that file. From the repository root, run

```sh
uv run python -m egyptian_ratscrew.paper
uv run pytest \
  tests/test_egyptian_ratscrew_paper.py \
  tests/test_egyptian_ratscrew_nine.py \
  tests/test_egyptian_ratscrew_termination.py
```

The replay tests check both slap choices, both seats laying the sandwich, and all renamings of the four distinct ordinary ranks. The Markov-chain tests also compare trajectories against the separate rules engine. These checks protect the implementation of the stated rules. They cannot decide which house rules your group intended.

The study guide and notebook in `egyptian_ratscrew/` cover larger experiments. Which extra slap patterns destroy every trap in a deck? The run-of-four escape covers only one deal.
