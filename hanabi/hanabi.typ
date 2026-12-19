#import "/tools/study.typ": study
#import "/tools/editions.typ": phone, fitw, visb, vis
#show: study.with(title: "One turn too late to ask", game: "Hanabi")

#let witness = json("results/forced-choice.json")
#let deductions = json("results/deductions.json")
#let worlds = calc.fact(5)
#assert(worlds == 120)
#assert(worlds / 5 == 24)
#assert(witness.seed == 5)

A team has scored 23 of Hanabi's possible 25 points. White and blue each need their five. One card remains in the draw pile. You can see the white five in your partner's hand. The blue five is either in your own hand, which you cannot see, or still in the deck. Seven of the eight clue tokens are available. What should you do?

Give a five clue. It identifies a playable card, but its other effect matters just as much. Nobody draws. Your partner now gets to act while the last card is still in the deck, and your partner can see which of the two places contains the blue five.

This paper follows that decision through a recorded, fully checked family of deals. Delaying the last draw permits a strategy that wins every deal in the family. Following a different legal continuation leaves a final choice that no player can solve with certainty, even though an observer who sees every card can solve every deal. The distinction is between knowing that a winning move exists and knowing which move it is.

= The game and the information

Hanabi is cooperative. Players hold their cards facing outward, so each player sees the other hands but not their own. There are five colors, each with three ones, two twos, two threes, two fours, and one five. Thus each color contributes ten cards and the deck contains fifty. In the standard two-player game each hand begins with five cards.

Each color has a pile. A one starts it, a two follows its one, and so on up to five. Each successful play adds one point. A card played too early or after its rank is already on the pile is discarded and costs a life. The team starts with three lives. In the rules used here, losing the last life ends the game at zero points.

On a turn, play a card, discard a card, or give a clue. A play or discard draws a replacement if the deck is nonempty. A discard restores one clue token and is forbidden when all eight tokens are available. Completing a pile with its five also restores a token, up to the limit of eight.

A clue costs one token. It names a color or rank in another player's hand and marks every matching card, not an arbitrary subset. It must touch at least one card. The absence of a mark is information too. After a red clue, every unmarked card in that hand is known not to be red.

Drawing the last card starts the final round. Each player, including the player who drew it, receives one further turn. In a two-player game, if Alice draws the last card, Bob acts once and Alice then acts once. A clue before that draw postpones the final round. A clue after it spends one of the remaining turns.

These are the rules implemented by the repository's #link("https://github.com/arclabs561/games/blob/main/hanabi/rules.py")[rules engine]. They follow the standard game as formalized in Bard et al., #link("https://arxiv.org/abs/1902.00506")[“The Hanabi Challenge”] (2020). Variants that permit discarding at eight tokens or retain the board score on the last strike need separate treatment.

= A clue that buys the right turn

Call the player who sees the white five Alice, and its holder Bob. Alice acts first in the opening position. Only the white and blue fives remain unplayed among the five cards of rank five. The other three fives are already on the table. Therefore a card marked by a five clue is playable even if its holder does not yet know its color.

The following two branches exhaust the possibilities. They are branches of a player strategy, because Bob chooses between them by inspecting Alice's visible hand.

#table(columns: (1fr, 1fr), inset: 6pt, stroke: none,
 table.hline(), table.header([Blue five in Alice's hand], [Blue five in the deck]), table.hline(),
 [Alice clues Bob's five.], [Alice clues Bob's five.],
 [Bob sees blue five and clues it.], [Bob sees no blue five and plays white five.],
 [Alice plays blue five and draws the last card.], [Bob draws the last card, the blue five.],
 [Bob plays white five. Score 25.], [Alice clues Bob's new five.],
 [The game ends at perfection.], [Bob plays blue five. Score 25.], table.hline())

In the left branch, the last draw occurs on Alice's blue-five play. Bob's next turn is available for white. In the right branch, the last draw occurs on Bob's white-five play. Alice can spend her final turn identifying blue because Bob still has his own final turn to play it.

Token accounting also works. The first clue takes seven tokens to six. In the left branch Bob's clue takes six to five, and the two successful fives restore tokens. In the right branch white restores the token spent on the first clue, leaving enough for Alice's second clue. Neither line relies on an illegal discard or a clue that marks no card.

There is no hidden branch of the form “if my own card is blue.” Bob's visible observation selects the branch. Alice's later clue identifies a card in Bob's visible hand. The card holders use rank information and completed piles to justify their plays. This is what makes the plan executable at the table.

The repository checks this plan on all #worlds worlds of a constructed family. After the first 57 recorded actions, 96 worlds put blue five in Alice's hand and 24 put it in the deck. Both lines finish with 25 points on turn 61. These counts describe the constructed family, not frequencies estimated from ordinary play.

= The same cards, one turn too late

The saved continuation discards instead of giving Alice's first clue. That discard draws the final card. There are now two points to score and two turns left. Spending either turn on a clue leaves at most one successful play, so cannot complete both piles.

After the next recorded move, only blue five remains to be played. The score is 24 and the acting player has exactly one turn left. The other hand is fixed. The acting player's own hand contains the following five distinct card values, in an unknown order.

#table(columns: (1fr, 1fr), stroke: none, inset: 6pt,
 table.hline(), table.header([Card], [What a play does]), table.hline(),
 [Green two], [Loses a life], [Yellow one], [Loses a life],
 [Red one], [Loses a life], [White one], [Loses a life],
 [Blue five], [Completes the game], table.hline())

Green, yellow, red, and white are complete. Blue is at four. There are three lives and eight tokens, so an incorrect play ends the game at 24 after losing just one life. A clue also ends at 24. Discarding is forbidden at eight tokens. The only winning action is to play the slot holding blue five.

In one world, the hand from oldest to newest is green two, yellow one, red one, white one, blue five. In another, white one and blue five exchange positions. Playing slot five wins in the first world and fails in the second. The player sees the same partner hand and the same history in both.

Two worlds suffice to disprove a guaranteed winning choice between those two slots. The stronger construction permits all #worlds orders of the five cards. Every slot contains blue five in exactly #int(worlds / 5) worlds. No clue or count distinguishes those orders for the acting player.

= Why a common view is a proof obligation

It is easy to draw two hidden hands that look the same now. That is not enough. Earlier clues might distinguish them. A previous visible card might force one order. The public sequence of plays and discards might eliminate a candidate. A valid example must preserve the player's entire information history.

The saved witness starts from standard two-player seed #witness.seed. It records the fifty-card deck and a prefix of 59 actions. Five physical deck positions, numbered from zero, are permuted.

$ 36, 38, 42, 44, 49. $

All five cards are eventually drawn by the observing player and remain in that player's hand. Their values are never publicly revealed during the prefix. Replaying the same actions over every permutation preserves the standard card multiplicities and keeps every action legal.

The checker compares the public events and partner's visible hand throughout the prefix. At each of the observing player's thirty decision points, it also compares the full observation text, including the history and the card-counting candidate lists. All observations agree. The final five cards have unrestricted clue masks. This is a finite verification of an indistinguishable family, not an inference from similar-looking diagrams.

There are twelve legal final actions in each world. Five are card plays. The fixed partner hand admits seven distinct rank or color clues. The checker applies all twelve actions directly through the rules engine. Every action ends the game. Exactly one reaches 25 in each world. The resulting values are exact because there is no continuation left to search.

This verification proves that the family can occur under a legal common prefix. It does not prove that a particular established convention or well-played team would produce that prefix. An agreed policy can make some histories less likely or impossible. The family is an information obstruction at a reachable decision, not a model of typical expert errors.

= A sharp one-in-five limit

An information set is a collection of possible worlds consistent with what a player has observed. Here the information set has #worlds worlds. A player policy assigns an action, or a probability distribution over actions, to the observation history. The policy must make the same assignment in worlds with the same history.

For each slot $i$ from one to five, let $p_i$ be the probability that the player plays that slot. The player may instead give a clue, so the sum of the five probabilities is at most one.

$ sum_(i=1)^5 p_i <= 1. $

*Proposition 1.* In the constructed final-turn family, the largest success probability that a player can guarantee in every world is exactly $1/5$.

*Proof.* At least one slot has play probability at most $1/5$. Otherwise the five probabilities would sum to more than one. Choose a world with blue five in that slot. Only playing that slot wins, so success in this world has probability at most $1/5$.

Conversely, choose each slot with probability $1/5$ and always play. Every world has exactly one winning slot, so the success probability is $1/5$ in each world. This matches the upper bound. #h(1fr)$qed$

A fixed slot choice has worst-case success zero. Randomizing improves the guarantee because the unknown order cannot make the chosen slot always wrong. The guarantee is about the chance of perfection, not about preserving 24 points, which all twelve actions do here.

Now consider a separate experiment in which an outside procedure selects the #worlds worlds uniformly. Each slot contains blue five in one fifth of the worlds. The average success probability of any policy is

$ (p_1 + p_2 + p_3 + p_4 + p_5) / 5 <= 1/5. $

Any policy that always plays a card attains this average, including a fixed slot choice. Its expected score is

$ 24 (4/5) + 25 (1/5) = 24.2. $

An observer who sees the hidden hand always chooses blue five and scores 25. The difference of 0.8 points in this conditional experiment is entirely due to information at that final decision. It is not an estimate of the cost of hidden information across randomly shuffled Hanabi games.

Uniform selection of worlds is an explicit assumption of this experiment. Indistinguishability alone does not establish equal posterior probabilities under an actual team's policy. The worst-case proposition needs no distribution over worlds. This separates a guarantee from an average and prevents a convenient counting measure from becoming an unsupported behavioral claim.

= What an omniscient solver can establish

An open-game solver sees both hands and the entire deck. It still obeys turn order, hand capacity, tokens, and the ending rule. A clue provides it no new information, but remains a legal way to pass a turn without drawing. Its best achievable score on a particular deal is that deal's open-game ceiling.

*Proposition 2.* For a fixed deal, any legal player's realized score is at most the open-game ceiling.

*Proof.* Give the open solver the player's actual sequence of legal actions. Seeing more cards does not invalidate those actions. Thus the solver can obtain that score. Maximizing over all its legal action sequences cannot produce a smaller value. #h(1fr)$qed$

The converse claim fails. Having a perfect open-game continuation in every world of an information set does not imply that one player policy wins every world. In the final-turn example, every world has ceiling 25. The winning slot varies across indistinguishable worlds.

In words, “for each world there is a winning move” differs from “there is a move that wins in each world.” The order of these two requirements is the whole difficulty. A search that picks the best action separately after looking inside each hidden hand satisfies only the first.

The repository's #link("https://github.com/arclabs561/games/blob/main/hanabi/results/h1.md")[H1 report] applies open search to 20,000 seeded standard two-player deals. It certifies 276 deals as unable to reach 25 and resolves the remaining deals as winnable. The winnable fraction is 0.9862, with reported 95% Wilson interval 0.9845 to 0.9877. These are sampled deals with exact verdicts, not an exhaustive enumeration of full-deck orders.

A winning search result is backed by an action sequence replayed through the rules engine. Losing results can be certified by insufficient time, insufficient storage, or failure in an easier relaxation. Allowing one player to hold every hand, for example, removes constraints. If even that easier problem cannot reach 25, neither can the original deal. A failed heuristic search alone would not be a certificate of impossibility.

The open-game distinction follows van den Bergh's 2015 thesis, “Hanabi, a co-operative game of fireworks.” Baffier et al.'s 2017 paper, “Hanabi is NP-hard, even for cheaters who look at their cards,” concerns a growing solitaire model with different drawing and ending rules. Its complexity theorem is not a running-time lower bound for the fixed fifty-card game studied here. The repository's #link("https://github.com/arclabs561/games/blob/main/hanabi/results/open-game.md")[open-game analysis] describes that model boundary.

= Counting cards together

Knowing the remaining multiset does not reveal its order. Yet accounting for cards jointly can sometimes reveal a slot that separate candidate lists miss. This is a different information issue from convention-based signaling.

A recorded example in the repository's deduction analysis has three unresolved slots. Write R5, B5, and Y5 for the unique red, blue, and yellow fives. Their separate candidate lists are as follows.

#table(columns: (auto, 1fr, 1fr), stroke: none, inset: 6pt,
 table.hline(), table.header([Slot], [Separate list], [Joint deduction]), table.hline(),
 [1], [R5 or B5], [R5 or B5],
 [2], [R5 or B5], [R5 or B5],
 [4], [R5, Y5, or B5], [Y5], table.hline())

There is only one red five and one blue five in the deck. Slots one and two must consume those two cards, in either order. Neither is then available for slot four. That slot must be yellow five. Since the yellow pile is at four, the card is immediately playable.

*Proposition 3.* Suppose a set of $k$ hand slots can contain cards from only $k$ available physical copies. If a complete assignment of cards to slots exists, those slots consume all $k$ copies. No outside slot can use one of them.

*Proof.* Each of the $k$ slots requires a distinct physical card. They draw from a supply of exactly $k$ cards, so none of that supply remains for a different slot. #h(1fr)$qed$

The three-slot example applies this counting argument with $k=2$. It proves a deduction from multiplicities and clues without interpreting why the partner chose a clue. Distinguishing physical copies matters for ranks that have duplicates. Two slots that can each be a red one do not compete for a unique red one when several copies remain.

In the saved #link("https://github.com/arclabs561/games/blob/main/hanabi/results/deductions.json")[deduction results], joint accounting identifies #deductions.players.at("2").newly_safe newly safe slot instances over #deductions.players.at("2").turns two-player decision points and #deductions.players.at("3").newly_safe over #deductions.players.at("3").turns three-player decision points. The analysis counts literal deductions and ignores conventions. It does not show that players failed to know these cards, nor that supplying the deductions would improve their scores.

For the final-turn family, joint accounting already knows all five card values. The remaining uncertainty is purely their permutation. Better inventory accounting cannot identify blue five's slot because every possible slot assignment survives the entire observation history.

= Timing, knowledge, and responsibility

The earlier clue changes more than the player's list of candidate cards. It changes which player acts before the deck empties. That makes a visible fact available to the player who can use it. The successful two-branch strategy therefore has both an informational explanation and a scheduling explanation.

The final-turn impossibility should not be used to excuse the earlier discard. At the last decision the information loss is unavoidable. At the earlier decision, the checked clue strategy wins all #worlds deals. A local impossibility theorem and a preventable earlier mistake can both be true of the same game.

Nor does a score below the open ceiling, by itself, prove a mistake. Some information sets force a loss relative to the omniscient benchmark. Others allow a common winning strategy that a team misses. To distinguish them requires studying the player observations and feasible policies, not merely subtracting two scores.

The #link("https://hanabi.github.io/level-8#burning-end-game-stalling")[H-Group endgame guide] discusses spending a clue to delay a draw when the final round would start too soon. The construction here provides a finite example of that timing principle under the stated rules. It does not establish that stalling is always best. If all necessary cards are identified and enough turns remain, the same extra clue may offer no benefit.

= Checks and questions to try

The central result rests on two layers. The saved witness and rules engine establish the reachable information set and the twelve terminal action values. Proposition 1 then proves the optimal guarantee for any policy on that information set. The earlier rescue strategy is checked independently by replaying both branches across the same family and verifying that identical observations never demand different choices.

From the repository root, run `uv run python -m hanabi.forced_choice` to replay the witness. The #link("https://github.com/arclabs561/games/blob/main/hanabi/results/forced-choice.json")[saved deck and action prefix] are the evidence input. The #link("https://github.com/arclabs561/games/blob/main/tests/test_hanabi_forced_choice.py")[focused tests] additionally track physical card positions and check final branches with a brute-force solver. No learned model, fresh simulation, or external game download is needed for this result.

*Exercise.* Replace the final five-card hand by a hypothetical hand of $m$ slots, exactly $r$ of which win. Suppose every placement of the $r$ winning cards is possible and indistinguishable. What is the best worst-case success probability?

*Check.* Uniformly choosing a slot gives $r/m$ in every world. For any other distribution, choose the $r$ slots with smallest probabilities. Their sum is at most $r/m$, since their average cannot exceed the average of all $m$ slot probabilities. Put the winning cards in those slots. This proves the matching upper bound. The argument is abstract and does not assert that every such family is reachable in standard Hanabi.

*Open question.* Across ordinary shuffled deals, how close can one fixed information-respecting team policy come to the open-game ceiling? The final-turn family proves that ceilings need not be simultaneously attainable after a common history. The rescue strategy proves that this particular trap can be avoided earlier. Neither result measures the best achievable average from the start of the game.
