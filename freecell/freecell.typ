#import "/tools/study.typ": study
#import "/tools/editions.typ": phone, fitw, visb, vis
#show: study.with(title: "Which home moves can cost the game?", game: "FreeCell")
#let record = json("results/home-choice-5319.json")
#assert(record.reachable == 20)
#assert(record.home_prefix.len() == 10)
#assert(record.wins.at(0).line.len() == 171)
#assert(record.wins.at(1).line.len() == 309)
#let names = "A23456789TJQK"
#let suits = ("C", "D", "H", "S")
#let card(c) = names.at(calc.floor(c / 4)) + suits.at(calc.rem(c, 4))
#let move(m) = card(m.at(0)) + " → " + if type(m.at(1)) == int { card(m.at(1)) } else { m.at(1) }

Sending a card to its foundation removes it from the work of the game. Usually that is progress. Sometimes the card was also a shelf, and another card still needs that shelf.

Microsoft deal 5319 gives a small, checkable example. Play with *one free cell*, rather than the usual four. Ten cards can go straight home from the deal. Send all ten and the game is lost. Keep either 3♦ or 4♥ out, sending the other nine home, and a winning continuation exists. The difference can be certified without trusting a solver's verdict alone.

This paper follows that choice from the exposed cards to a proof of loss. It then proves a sufficient condition for safe home moves. The distinction matters to both players and programs. A legal home move need not preserve a win, while a safe home move does.

= Rules and the decision

A standard deck has four suits, thirteen ranks in each suit. Clubs and spades are black. Diamonds and hearts are red. The tableau has eight columns. Only the exposed card of a column may move. Each free cell holds one card. A card may move into an empty free cell, onto an empty column, or onto an exposed card one rank higher of the other color. Thus 2♣ can go on 3♦, but not on 3♠ or 4♦.

Each suit also has a foundation, built from ace through king. An exposed card, or a card in a free cell, may go home when every lower card of its suit is already home. In the model here, foundation cards never return. Every move moves one card. A software interface that moves a run at once must be understood as a sequence of legal single-card moves. The goal is to send all cards home.

The one-cell restriction is part of the example, not a claim about the usual four-cell play of this deal. Nor does the example concern a version that lets foundation cards return. Changing either rule changes the decision problem.

After nine home moves that retain 3♦, the relevant exposed cards are as follows. Cards in each table cell run from buried to exposed. The free cell is empty.

#table(columns: (1fr, 1fr, 1fr), inset: 6pt, stroke: none,
 table.hline(), table.header([Column 3], [Column 4], [Column 6]), table.hline(),
 [⋯ Q♦], [⋯ J♠ 2♣], [⋯ 3♦], table.hline())

Try these two moves. Put 2♣ on 3♦. Then put the newly exposed J♠ on Q♦. The jack moves without using the only free cell. If the three has gone home, it cannot provide this route. That observation explains a useful local rearrangement. It does not, by itself, prove that every route after sending the three home fails. The loss certificate will establish that stronger claim.

= A deal a reader can reconstruct

The full deal is below. The first card in each row is deepest. The last is exposed. Here and in the move records, C, D, H and S mean clubs, diamonds, hearts and spades, and T means ten. The notation avoids depending on color printing.

#table(columns: (auto, 1fr), inset: 5pt, stroke: none,
 table.hline(), table.header([Column], [Deepest to exposed]), table.hline(),
 [1], [JC 6S 6H 5D 5H QC 2S],
 [2], [JH 8C 9C TD 9D 6C 5S],
 [3], [5C KH 8S 7H QD 3H AS],
 [4], [4D TC 9S JS 2C 2D AD],
 [5], [4C TH 4S 6D 3C 2H],
 [6], [JD 8D 8H 3D AH 3S],
 [7], [QS 7S 7C KS KC TS],
 [8], [AC QH 9H KD 7D 4H], table.hline())

A legal sequence of ten home moves is

#block(inset: 8pt)[#record.home_prefix.join(" → ")]

Each arrow here means “then send the next named card home,” not a tableau placement. The first move exposes 3H, which must wait for AH and 2H. Sending 2S exposes QC in column 1. Sending AD then 2D exposes 2C in column 4. The ten-card sequence stops with foundation heights

$ (h_C, h_D, h_H, h_S) = (0, 3, 4, 3). $

The nonnegative integer $h_C$ is the highest club rank home, with zero meaning that even the ace is absent. The other three heights have the same meaning. Since foundations are built without gaps, the sum of the four heights counts the cards home.

The opening choice is not just between “act” and “wait.” There are two distinct useful cards to retain. Each retained card supports a different black card.

#table(columns: (1fr, 1fr, 1fr), inset: 5pt, stroke: none,
 table.hline(), table.header([Retain], [Support used], [Checked win]), table.hline(),
 [3D], [2C on 3D], [#record.wins.at(0).line.len() moves],
 [4H], [3C on 4H], [#record.wins.at(1).line.len() moves], table.hline())

The lengths count all moves from the original deal, including the nine opening home moves. Neither length is asserted to be shortest. A shorter witness would change the length of the certificate, not the existence of a win.

= Following the winning branches

The stored line retaining 3D sends these cards home first.

#block(inset: 8pt)[#record.wins.at(0).line.slice(0, 9).map(m => card(m.at(0))).join(" → ")]

It then uses a slightly different order from the two-move demonstration. Its next five moves are reproduced directly from the saved witness.

#table(columns: (auto, 1fr), inset: 5pt, stroke: none,
 table.hline(), table.header([Move], [Action]), table.hline(),
 ..record.wins.at(0).line.slice(9, 14).enumerate().map(((i, m)) => (str(i + 10), move(m))).flatten(),
 table.hline())

Move 10 puts 2C in the cell, uncovering JS. Move 11 puts JS on QD. Move 12 transfers 2C from the cell to 3D, freeing the cell for 5S. With 5S removed, 6C is exposed and can move onto 7D. Every destination is exposed at the instant it is used. The direct two-move demonstration reaches the same position after moving the jack and two, saving the temporary visit to the cell. The published witness is retained as recorded rather than silently shortened.

The other winning branch sends 3D home and retains 4H. Its first nine moves are

#block(inset: 8pt)[#record.wins.at(1).line.slice(0, 9).map(m => card(m.at(0))).join(" → ")]

The next four moves show the retained four doing its work.

#table(columns: (auto, 1fr), inset: 5pt, stroke: none,
 table.hline(), table.header([Move], [Action]), table.hline(),
 ..record.wins.at(1).line.slice(9, 13).enumerate().map(((i, m)) => (str(i + 10), move(m))).flatten(),
 table.hline())

Removing 3C exposes 6D. That permits 5S to leave column 2. Moving 4H onto 5S exposes 7D in column 8. Finally 3C moves out of the cell onto 4H. The cell is empty again, but several exposed cards have changed. The four was useful even though it did not stay in its original column.

A winning prefix is still not a winning proof. The saved JSON includes every remaining single-card move. The replay checker starts from the full deal, checks each source and destination against the rules, and requires all 52 cards to be home at the end. The two prefixes above illustrate why the supports matter. The full replays certify that their benefit can be carried through to a win.

= How twenty positions prove a loss

For the losing branch, a long search diary is unnecessary. Starting after all ten home moves, unpruned enumeration finds exactly #record.reachable reachable positions with literal column locations. It uses no automatic home moves and does not identify columns by permutation. Across this entire set, the only foundation tuples are

#table(columns: (1fr, 1fr), inset: 5pt, stroke: none,
 table.hline(), table.header([Foundation tuple], [Cards home]), table.hline(),
 ..record.foundations.map(f => (f.map(str).join(", "), str(f.sum()))).flatten(), table.hline())

Thus only 5H can join the opening ten cards. In particular, AC never goes home. But a count and two tuples are a summary of evidence. The reason they prove impossibility is a property of the entire set of positions.

*Closed-set theorem.* Let $s$ be a position under fixed rules. Suppose a finite set $F$ contains $s$, contains no won position, and contains every legal successor of every position in $F$. Then no winning line starts at $s$.

*Proof.* After zero moves the position is $s$, which belongs to $F$. Suppose the position after $k$ moves belongs to $F$. Closure says that the position after the next legal move also belongs to $F$. Induction puts every position along every finite legal line in $F$. Since no position in $F$ is won, no such line wins. A winning play must finish after finitely many moves, so there is no omitted infinite-play exception. ∎

A set with these properties is called a *fence*. It need not be the smallest possible fence and it may contain unreachable positions. Extra positions are harmless if closure and absence of wins still hold. Missing a legal successor is fatal to the argument. A search that stops because memory runs out does not establish closure.

For deal 5319, the producer enumerates the set using the move engine in `brute.py`. The test independently checks successors using `rules.py`. It checks the starting position, the number of positions, both foundation tuples, absence of wins, and closure under every move returned by the second engine. This separation is useful because a move omitted by the producer may be exposed by the checker.

The committed JSON stores the opening, the two complete winning lines, the count, and the foundation summaries. It does *not* store the twenty positions themselves. The test regenerates those positions and checks the resulting fence. That is a small reproducible certificate construction, rather than an archived list one can inspect without running the producer. Both the rules and the independence of the two implementations remain part of the trust boundary.

There is also a precise way to locate the losing decision. Replay either winning line's first nine moves. Its retained card has a legal home move. Taking that move produces exactly the root of the twenty-position losing fence. Declining it has a checked winning continuation. So the tenth move really changes a winnable position into a lost one. The evidence is stronger than merely observing that two different games had different outcomes.

= A condition that makes home moves safe

Call a legal move *safe* if making it cannot turn a winnable position into a lost one. This is an existence claim about winning continuations. It does not promise a shortest solution, an easy solution, or preservation of every tableau arrangement.

The simplest useful rule asks which cards could ever sit directly on the card about to leave. A red seven can support only black sixes. A black four can support only red threes. The identities of those possible passengers are fixed by rank and color.

*Safe-support theorem.* Suppose a card $x$ has a legal home move. If every card that could sit directly on $x$ is already home or is an ace, sending $x$ home is safe.

*Proof.* Take any winning line from the current position. Imagine playing it after sending $x$ home immediately. Omit the later moves of $x$. No non-ace card can be placed on $x$, because all such cards are already home and never return. If the old line puts an ace on $x$, send that ace home instead. This is legal whenever the ace is exposed, since an ace requires no predecessor. Omit that ace's later moves as well.

Nothing can be placed on an ace because no rank lies below one. Therefore this change does not remove another needed support. All other moves keep their original destinations, or gain space because the removed cards no longer occupy a column or cell. If a source card beneath a removed card becomes exposed earlier, it remains available when its old move is reached. The transformed line is legal and ends with all cards home. ∎

For aces the condition has no passengers to check. For twos the possible passengers are aces. Both ranks are therefore safe whenever their home moves are legal. For a red three, both black twos being home is sufficient. This test fails for 3D in the example because 2C is still outside. Failure of a sufficient test does not prove that a move is dangerous. Here the fence supplies that extra proof.

= A more permissive rule and its limit

The sufficient test above waits until passengers are already home. It can be strengthened by allowing passengers that can go home as soon as they are exposed. Keller's explanation of autoplay uses 7D as an example. Suppose 6D, both black fives, and 4H are home. The diamond seven can go home. Any black six that would sit on it can instead go home. Any 5H that would sit on such a black six can also go home. No black four remains outside to need 5H.

Here is the general condition, often called Horne's rule in solver discussions. The card to send home has rank $r$ and has a legal home move. Both foundations of the opposite color must have height at least $r-2$, and the other foundation of its own color must have height at least $r-3$. A negative lower bound imposes no condition.

*Proof of sufficiency.* In a winning line, redirect any opposite-color card of rank $r-1$ that needs the removed card to its own foundation. Its suit already has ranks through $r-2$ home. Redirect any card of rank $r-2$ that needs one of those redirected cards home as well. In the original card's suit this rank is already home, since the original home move was legal. In the other suit of that color its predecessor of rank $r-3$ is home by hypothesis. Finally, any opposite-color card of rank $r-3$ is already home, so the chain of possible displaced passengers ends. Omitting subsequent moves of redirected cards leaves a legal winning line, by the same space-preserving argument as before. ∎

The proof uses permanent foundations. It also concerns single-card legality, even if a program displays a multi-card animation. A solver may apply the rule repeatedly because each application preserves the existence of a win from the position then reached. This does not justify applying *every* available home move. The ten-card opening is a counterexample to that broader policy.

Neither safety condition is necessary. A red three may be harmless in a particular deal even with a black two outside, because the two has another route. Establishing that fact may require information about the rest of the board. A foundation-only condition is useful precisely because it gives a sufficient answer without solving the whole deal.

= What the certificates do and do not say

A win has an asymmetric proof burden. One legal complete line suffices. A loss must exclude all lines. The fence does so by induction over a finite closed set, without listing every possible play. Cycles may create infinitely many move sequences, but closure handles them without having to unwind them.

More cells give a simple monotonicity result. If a deal is winnable with $c$ cells, it is winnable with $c+1$ cells. Replay the same line and leave the extra cell unused. The converse is false in general. Accordingly, a one-cell loss cannot be advertised as a four-cell loss. It is a result about the specified resource limit.

Even the phrase “all reachable positions” needs its representation beside it. If a search sorts columns to identify equivalent positions, its count can be smaller than a search keeping columns fixed. If it automatically plays safe cards home, it explores a reduced graph. Such reductions can preserve solvability without preserving the literal count of positions. The twenty-position claim in this paper avoids both reductions.

Finally, individual achievements need not combine. Being able to move a card in one line and a second card in another does not show that both can be moved in a common winning line. The temporary shelves and the single cell compete. A proof about a complete continuation must follow the same sequence throughout.

= Reproduce, then vary the question

The repository's #link("https://github.com/arclabs561/games/blob/main/freecell/results/home-choice-5319.json")[saved witness record] is the source for the move prefixes and lengths printed here. The paper reads it directly and asserts the opening length and certificate count at build time. The full deal comes from the Microsoft deal generator in #link("https://github.com/arclabs561/games/blob/main/freecell/deals.py")[the deal module].

The focused check is

```text
uv run pytest tests/test_freecell_home_choice.py
```

The tests replay both winning lines, check that the retained cards actually support the stated black cards before going home, verify the common losing child of the two nine-move prefixes, and check the regenerated fence. A further reproducibility test reruns both solvers when a C compiler is available. No claim of optimal move count is tested or needed.

For a paper-and-cards exercise, take the 3D-retaining prefix and replace its next three moves by 2C onto 3D, then JS onto QD. Check that the resulting position equals the recorded position after move 12, including the empty free cell. The continuation can then be replayed unchanged. The answer gives a winning line two moves after the nine-card prefix instead of three, hence a line one move shorter than that stored witness. This is a local improvement, not a shortest-path proof.

A harder question is to find a compact human explanation of the twenty-position fence. Which exposed cards can ever change, and which buried cards remain inaccessible? A short invariant could replace enumeration, but it must exclude every legal move, including moves into the single cell. “There is nowhere useful to put the two” is an intuition to test, not yet a proof.

= Sources and attribution

#link("https://www.solitairelaboratory.com/fcfaq.html")[Michael Keller's FreeCell FAQ] supplies the deal 5319 example and credits its AllPlay analysis to Joe McCauley. It also explains the safer autoplay test. The repository's two winning lines were found independently by its two solvers.

The #link("https://github.com/arclabs561/games/tree/main/freecell")[repository study] documents the rules and algorithms. Its #link("https://github.com/arclabs561/games/blob/main/tests/test_freecell_home_choice.py")[certificate tests] check the counterexample.
