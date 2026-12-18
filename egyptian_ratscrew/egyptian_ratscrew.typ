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
#let E = json("bystander.json")
#let B = E.balanced
#let F = E.fair_shuffle
#let C = json("census.json")
#let L = json("full_deck.json")
#let T = C.ten_card_witness
#let card(x) = box(width: 0.31in, height: 0.43in, stroke: 0.6pt, radius: 3pt,
  fill: if x == [J] { rgb("#edf2f7") } else { white }, align(center + horizon, x))
#let hand(..xs) = stack(dir: ltr, spacing: 3pt, ..xs.pos().map(card))
#let ratio(s) = {
  let parts = s.split("/")
  if parts.len() == 2 { $frac(#parts.at(0), #parts.at(1))$ } else { s }
}
#context if target() == "html" { html.elem("h1")[Can You Slap Your Way Out?] } else { align(center, text(18pt, weight: "bold")[Can You Slap Your Way Out?]) }
#align(center)[Experiments with six, nine and ten cards]

Give yourself these five cards and your opponent these four, with the top card on the left. You lead. Slap every pair or sandwich and keep playing. Can either of you collect the other player's hand?

#figure(visb(grid(columns: (auto, auto), column-gutter: 12pt, row-gutter: 8pt,
  [You], hand([J], [2], [4], [6], [7]),
  [Opponent], hand([2], [3], [5], [J]))),
  caption: [A nine-card challenge. Either player may take any slap.])

Even winning every slap will not finish this deal under the rules below. We can check both choices at the first sandwich.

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

This gives an induction. At every slap the position has this shape. Either choice leads, without an ending, to another slap with this shape. The players may alternate winners, toss coins, or give every pile to the same person. None of those schedules escapes.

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

How regular are those 92 cards? If the same player wins both slaps, the total is exactly 92. If the winners differ, both gaps are short or both are long. That gives 70 or 114 cards, each with probability $p(1-p)$. Evenly matched players see the most variation.

== One house rule breaks the proof

Also allow slaps on four ascending or descending consecutive ranks. The opening now offers a slap at card 6, on `2 3 4 5`. If the original leader wins this slap and the next one, on a pair of jacks at card 12, the opponent is empty after card 14.

The new rule distinguishes the numbers' order. Our arbitrary renaming of $a,b,c,d$ no longer preserves the rules. Under a convention that requires taking every card, one further card makes a sandwich and collects the last pile at card 15.

= A fair three-player game with infinite mean

Deal the same nine cards evenly among three players. Each row reads from top card to bottom. Player 1 leads. Go around the table in order, skipping empty hands. All three players can still slap.

#table(columns: (auto, 1fr), inset: (x: 6pt, y: 5pt),
  table.header([Player], [Hand]), table.hline(),
  ..B.hands.enumerate().map(((i, h)) => (str(i+1), h.map(str).join("  "))).flatten(), table.hline())

The first slappable pile appears at card #B.loop.decisions.first().card. Give it to player 3. After card #B.loop.loop_at the full position repeats every #B.loop.loop_length cards, with no further slap. The game can never end.

Give the first slap to player 2 instead. The next slap, at card #B.finish.decisions.last().card, decides the game. Even if a third slap comes up, its winner can change only the length of the game. Try to take the game away from the second winner.

#block(breakable: false)[
#table(columns: (auto, auto, auto), inset: (x: 4pt, y: 4pt),
  table.hline(), table.header([Second slap], [Third slap], [Last card]), table.hline(),
  [Player 1], [1, 2 or 3], [35, 46 or 46],
  [Player 2], [None], [#B.finish.cards.len()],
  [Player 3], [1, 2 or 3], [49, 49 or 36], table.hline())
]

Player 1 taking the first slap leaves both possibilities open. Choose each slap winner independently and uniformly. The chances of infinite play given the three possible first winners, in order, are
$ #ratio(F.given_first_winner.first()), quad 0, quad 1. $
Their average is #ratio(F.displayed), about 34%. Even a tiny positive probability of infinite play makes the mean duration infinite. For this conclusion the shares can be unequal. Player 3 only needs a positive chance at the first slap.

== How much did the choice of deal matter?

Shuffle the same deck uniformly. There are 36 ways to place two jacks and 21 ways to place the twos in the seven remaining spots. The five singletons can trade places without changing a single play. None can match another card or issue a challenge. Each of the #F.patterns patterns therefore represents the same number of shuffles.

Of these patterns, #F.certain_loop lead straight to a loop without a slap. Another #F.certain_end end with probability one. The remaining #F.mixed can go either way. The average probability of infinite play over all shuffles is #ratio(F.infinite), about *2.52%*. Dropping unfinished games would hide the reason the mean is infinite.

*Where do those fractions come from?* Between slaps everything is forced. Follow play until it ends, a full position repeats, or a slap comes up. Record 0 for a finish and 1 for a repeat. At a slap the probability is the average of the three probabilities after the pile is taken. Write the new leader first, keeping the seats in cyclic order. This rotation works because the shares are equal.

Starting from every pattern gives #F.states positions to evaluate, counting the starts and the positions just after slaps. Some equations depend on one another. Group together positions that can reach each other. Each group with a slap has a way out, so no group can keep slapping forever with positive probability. Solve the groups in order from the known values back to the deals. The largest simultaneous system has #F.largest_system unknowns.

`bystander.py` computes these fractions exactly. A separate simulator replays all seven finishes in the table and several turns around the 54-card loop.

*Why the number of players matters.* Return to the original two hands and give an empty third player a seat. Our rules let that player slap back in. Let player 3 take the first slap and player 1 the next. Player #E.finish.winner wins after #E.finish.cards.len() cards. The two-player no-escape proof covered only two choices at each slap. Adding a third choice invalidates that proof, even without adding cards.

*Does the last pile matter?* Bicycle requires one player to obtain all the cards. Keep our two slap rules and let the last player continue until the pile is collected. Now #E.collect_all.mixed starting patterns can go either way, up from #F.mixed. A player with an empty hand has time to slap back in. The probabilities of infinite play differ, though both round to 2.52%.

#block(breakable: false)[
== Can all three players stay in?

Deal #C.three_jacks.hands.map(h => raw(h.map(str).join(" "))).join([, ], last: [ and ]). Check the hands after the opening jack and 2, then three tricks later.

#align(center)[#table(columns: (auto, auto, auto, auto), inset: (x: 4pt, y: 4pt),
  table.hline(), table.header([After], [Player 1], [Player 2], [Player 3]), table.hline(),
  [`J 2`], [`4 5 J 2`], [`J 6`], [`3 J 7`],
  [3 more tricks], [`2 7 J 4`], [`J 3`], [`6 J 5`], table.hline())]

The three tricks are `4 J 3`, `6 J 5` and `7 J 4`. Each player collects once. Player 1 leads again. Exchange 2 with 4, 3 with 6 and 5 with 7 in the first row and you have the second. The next three tricks undo those exchanges. The position repeats every #C.three_jacks.period cards, and all three players still have cards.
]

*Wouldn't repeated ranks allow a slap?* Try `J 4 4`, `2 J 6` and `2 J 6`. Even the two adjacent fours in the first hand never meet on the pile.

#block(breakable: false)[
Write the hands as `J a b`, `c J d` and `e J f`, with ordinary ranks in place of the letters. Play past the opening `J c` without slapping.

#align(center)[#table(columns: (auto, auto, auto, auto), inset: (x: 5pt, y: 3pt),
  table.hline(),
  [Tricks 1, 3, 5], [`a J e`], [`f J a`], [`e J f`],
  [Tricks 2, 4, 6], [`d J b`], [`c J d`], [`b J c`], table.hline())]

Each row tests all three pairs of its letters. Avoiding a sandwich takes three different ranks in each row. The two rows can reuse the same three ranks, in any of six orders apiece. That gives $6 times 6 = 36$ deals with these jack positions and three given ordinary ranks. Two ranks cannot work.
]

= One more card changes the answer

At nine cards, exactly the same #C.at("9").both deck types admit a trap for two players and for three. Add a card and the agreement breaks. Try this deal. Player 1 has the extra card and leads.

#figure(visb(grid(columns: (auto, auto), column-gutter: 12pt, row-gutter: 6pt,
  ..T.hands.enumerate().map(((i, h)) => ([Player #str(i + 1)], hand(..h.map(x => [#x])))).flatten())),
  caption: [The first two cards make a pair. Player 3 can decide the game before laying a single card.])

Give the pair to player 3. After card #T.repeat_after the position repeats every #T.period cards without another slap. Give the pair to either of the players who laid it and play ends with probability one under fair slaps.

Where can the two twos and three jacks go? Choose two places out of ten, then three of the remaining eight. The other five ranks are distinct. This gives $45 times 56=2520$ equally likely patterns. The displayed pattern is the only one with any chance of infinite play. That chance is one third. So after a fair shuffle the probability is #ratio(T.chance). Deal five cards each to two players instead and every pattern finishes with probability one.

== Which question are we counting?

A deck type specifies each royal count and the multiplicities of the ordinary ranks. Require at least one royal and at most four cards per rank. For each type, deal in rotation and allow every sequence of slap winners.

#block(breakable: false)[
  #set par(justify: false)
  #table(columns: (1fr, auto, auto), inset: (x: 4pt, y: 4pt), align: (left, center, center),
    table.hline(), table.header([Ten cards], [2 players], [3 players]), table.hline(),
    [Types examined], [#C.at("10").two.deck_types], [#C.at("10").three.deck_types],
    [Can start trapped], [#C.at("10").two.with_trapped_deals], [#C.at("10").three.with_trapped_deals],
    [Can reach a trap], [#C.at("10").two.with_traps], [#C.at("10").three.with_traps], table.hline())
]

For #(C.at("10").three.with_traps - C.at("10").three.with_trapped_deals) of the three-player deck types, every initial deal has a route to a finish, yet one bad slap can put finishing out of reach.

From the finished positions work backward to mark every position with a route to a finish. The rest are traps. Now work backward from the traps. The first count uses deals inside traps. The second includes deals leading to them.

To test for continuing slaps, mark every position that can reach a slap. From the unmarked positions work backward again. Any positions left out of this second search force slaps forever. With three players there are none through ten cards. At nine cards the two-player example in the opening section does force them. The 52-card question remains open.

= Half every six cards

Put away the ten-card deal. Use the six cards `2 2 3 3 J Q`. Shuffle uniformly and deal alternating cards, three to each player. The first player leads, and each slap goes to either player with probability one half, independently. Count time in cards laid.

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

Each later card applies the same linear transition rule. Applying that rule repeatedly proves $q_(t+6)=q_t/2$ for every $t>=19$. Summing the vector proves the survival relation. Dividing adjacent totals proves the repeating next-card risks.

#block(breakable: false)[
= A full deck that must offer a slap

#link(L.source)[Christopher D. Long's loop] repeats its ordinary-card pattern after six tricks, of lengths #L.pattern_trick_lengths.map(str).join(", ", last: " and "). It contains no pair or sandwich of royal cards. Could its ordinary cards be assigned ranks so that no slap ever occurs?

]

Read the two hands from left to right. The first hand leads. Each winner appends the pile in played order and leads again. Here `C` stands for an ordinary card.

#block(breakable: false)[
  #for row in L.hands { par(raw(row)) }
]

Replace the Cs with four copies of each rank from 2 through 10. Give each physical card a label, starting at zero and continuing across both hands. These labels return to their original places after #L.physical_tricks tricks, or #L.physical_plays plays. During that return, #L.ordinary_conflicts pairs of ordinary cards appear one or two places apart within a pile. Each such pair must have different ranks to avoid a slap.

*Proof, using the checked conflicts.* Each card in the ring conflicts with the next two cards in either direction. Four occurrences of one rank would need four gaps of at least three places, hence twelve places around the ring. Only eleven are available. Each rank can occupy at most three ring cards, so the ring needs at least four ranks.

#figure(visb(image("figures/full-deck.svg", width: if phone { 80% } else { 65% })),
  placement: none,
  caption: [The eleven-card obstruction. A line means that two cards cannot share a rank. Every ring card also conflicts with every ordinary card outside the ring except possibly the three shown below it.])

Each rank used on the ring needs at least one more copy outside it. Every ring card conflicts with all outside ordinary cards except possibly #L.helpers.map(str).join(", ", last: " and "). Those three cards can supply at most three different ranks. The ring needs four. Some ordinary pair or sandwich must occur. #h(1fr)$qed$

Two programs check these conflicts. This proof rules out Long's loop. A different loop might work, even with slaps. The hands come from Long's linked example. Its license is unknown.

= What remains open

Can a full 52-card deck enter an inescapable trap under these slap rules?

The notebook simulates duration and winning chances for larger decks. Failure to observe a trap does not exclude a rare route into one. A stable ending rate pooled over many cards may conceal a periodic pattern like the six-card one.

Draw each slap winner independently, giving every player a fixed positive chance. If every reachable unfinished position has a route to an ending, play ends with probability one. There are finitely many positions. Choose one finishing route from each, let $L$ be their maximum length, and let $epsilon>0$ be the smallest probability of following one. Whatever the current position, the chance of surviving another $L$ cards is at most $1-epsilon$. Thus survival after $k L$ cards is at most $(1-epsilon)^k$.

This proves a geometric *upper bound*. It supplies neither the true rate nor constant next-card odds. The difficult premise for a full deck is still to rule out positions from which no ending can be reached.

#block(breakable: false)[
= Reproduce and challenge

The first two commands rebuild the six- and nine-card examples. The third checks Long's full-deck loop and writes its diagram. The census command checks the full nine- and ten-card census against `census.json` and needs a C++17 compiler. Run from the repository root.

```sh
uv run python -m egyptian_ratscrew.paper
uv run python -m egyptian_ratscrew.bystander
uv run python -m egyptian_ratscrew.full_deck
uv run python -m egyptian_ratscrew.census
uv run pytest tests/test_egyptian_ratscrew*.py
```

The tests replay both slap choices from both seats under all renamings of the four distinct ordinary ranks. They compare play against a second rules engine and group all 90,720 three-player rank orders.

Which extra slap patterns destroy every trap in a deck? The run-of-four escape covers only one deal.
]
