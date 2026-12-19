#import "/tools/study.typ": study
#import "/tools/editions.typ": phone, fitw, visb, vis
#show: study.with(title: "When drawing the right card breaks the play", game: "Yu-Gi-Oh!")

A Rescue Rabbit, a Gene-Warped Warwolf, Pot of Desires, and two irrelevant cards make a promising opening hand. Normal Summon Rabbit, banish it for its effect, and summon the two remaining Warwolves from the deck. There are now two Level 4 monsters on the field.

Instead, activate Pot first. Suppose that its ten-card cost banishes only irrelevant cards and you draw a Warwolf and another irrelevant card. Nothing essential was banished. Yet Rabbit can no longer summon a pair of Warwolves, because only one remains in the deck. Having two Warwolves in hand does not help when there is only one Normal Summon.

This paper studies that small failure carefully. The goal is two face-up Level 4 monsters before the End Phase, not victory in a duel. In a specified forty-card deck, an exact count gives a 21.734% success rate for always playing Pot first. Choosing whether to play it from the opening hand raises that to 24.304%. Against one known Ash Blossom & Joyous Spring, the best guaranteed probability falls to 12.779%. An opponent who is shown the opening hand can reduce it further, to 7.400%.

The first sections need only counting and card rules. The later sections explain the probability model, prove the policy claims, and distinguish an opponent's legal information from a solver's knowledge. All percentages in the main comparison condition on Pot being in the opening five.

= A small deck with a precise goal

The hypothetical deck contains one Pot of Desires, one Rescue Rabbit, two Goblindbergh, three Gene-Warped Warwolf, and thirty-three inert spells or traps with different names. The inert cards have no usable effects in this study. Begin with an empty field and an unused Normal Summon. There is no interference until the section introducing Ash Blossom. No tournament format or Forbidden and Limited List is assumed.

Only the following card properties matter. These are paraphrases of the #link("https://www.db.yugioh-card.com/yugiohdb/?request_locale=en")[Konami card database], as recorded in the repository study.

#table(columns: (1fr, 2fr), stroke: none, inset: 5pt,
 table.hline(), table.header([Card], [Relevant action]), table.hline(),
 [Rescue Rabbit], [A Level 4 monster. Banish the face-up Rabbit to summon two same-name Level 4 or lower Normal Monsters from the deck. Here those must be Warwolves.],
 [Goblindbergh], [A Level 4 monster. When Normal Summoned, it can Special Summon a Level 4 or lower monster from the hand, then changes itself to Defense Position.],
 [Warwolf], [A Level 4 Normal Monster. It has no effect supplying another summon.],
 [Pot of Desires], [Banish the top ten cards face down as the activation cost. On resolution, draw two cards.], table.hline())

Rabbit's summoned monsters are destroyed during the End Phase. The goal deliberately stops earlier. Goblindbergh's Defense Position does not matter, because the goal asks for two face-up Level 4 monsters and says nothing about attacking. Its Special Summoned companion may be Rabbit, another Goblindbergh, or a Warwolf. A Goblindbergh brought out this way was not Normal Summoned, so its effect cannot repeat.

There are no other Special Summons or effects that grant a Normal Summon. Those exclusions make a complete analysis possible. They also prevent the percentages from being interpreted as a forecast for a tournament deck.

= Which hands actually work?

For a hand, let $r$, $g$, and $w$ be its numbers of Rabbits, Goblindberghs, and Warwolves. Let $d$ be the number of Warwolves still in the deck. A card in hand and a card in the deck are different resources.

*Proposition 1.* In the model without interference, the pair is reachable exactly when at least one of the following conditions holds.

$ r >= 1 quad "and" quad d >= 2, $
$ g >= 1 quad "and" quad r + g + w >= 2. $

*Proof.* If the first condition holds, Normal Summon Rabbit and use its effect. If the second holds, Normal Summon one Goblindbergh and summon a different monster from the hand with its effect. These establish sufficiency.

For necessity, consider the only Normal Summon. A Normal Summoned Warwolf cannot bring out another monster. A Normal Summoned Rabbit has only the deck route described above. A Normal Summoned Goblindbergh needs another monster in hand. No inert card supplies a second route. Thus every successful line satisfies one of the displayed conditions. $qed$

This test explains three hands that a role count can confuse.

#table(columns: (1fr, 1fr), stroke: none, inset: 5pt,
 table.hline(), table.header([Available monsters], [Why the pair works or fails]), table.hline(),
 [Rabbit only, three wolves in deck], [Works. Rabbit needs no second monster in hand.],
 [Rabbit and two wolves in hand, one in deck], [Fails. The hand has monsters but the deck lacks Rabbit's pair.],
 [Two Goblindbergh in hand], [Works. One Normal Summon triggers one Special Summon.], table.hline())

A common abstraction assigns cards slots such as “lead” and “second monster.” Even insisting that different physical cards fill the two slots does not repair this example. Rabbit is not a lead whose needs can be read solely from the hand. Its resource is a pair remaining in another zone.

The repository compares the true play test with a two-slot prediction requiring a Rabbit or Goblindbergh and a distinct second Level 4 monster in hand. After Pot, the prediction says success on 18.477% of deals. On 2.478% of all deals it predicts success that the rules do not permit. On another 5.734% it misses a real success. These are unconditional error rates within the Pot-in-opening sample, not percentages of the predicted-positive or predicted-negative subsets.

= Counting a shuffled deck without listing its orders

Conditioning on Pot in the opening five leaves four uniformly chosen cards from the other thirty-nine. Once those are in hand, thirty-five cards remain. Pot removes ten, then draws two of the remaining twenty-five.

Write $binom(n,k)$ for the number of ways to choose $k$ objects from $n$ without ordering them. Physical copies are distinct in this count even when their effects are identical. The number of equally weighted opening, banish, and draw outcomes is

$ N = binom(39,4) binom(35,10) binom(25,2). $

#let choose(n,k) = {
 let v = 1
 for j in range(1,k+1) { v = v * (n - j + 1) / j }
 int(calc.round(v))
}
#assert(choose(39,4) == 82251)
#assert(choose(35,2) == 595)

The recorded exact denominator is 4,529,876,670,118,800. No random simulation is needed. Nor does the calculation have to visit that many objects. Group the cards into Rabbit, Goblindbergh, Warwolf, and inert cards. Their multiplicities after removing Pot are

$ (1,2,3,33). $

If the four-card opening has group counts $h_i$ and the deck has group counts $c_i$, its number of physical realizations is

$ product_(i=1)^4 binom(c_i,h_i). $

Repeat that product for the banished counts using the remaining deck, then for the drawn counts using the deck after the banish. Multiply the three weights. Proposition 1 determines whether each weighted outcome works before and after Pot. Summing the weights gives the exact event counts.

Why is it legitimate to forget order? None of the modeled actions depends on the order within the opening hand, within the ten banished cards, or within the two drawn cards. Each such partition comes from the same number of full deck permutations. Dividing that common multiplicity out leaves the displayed product of binomial coefficients.

This argument would fail if the player could act between the two draws, inspect the deck's top card, or change which cards were removed after observing an intermediate result. Those are different experiments.

= A decision is worth more than two extra cards

The exact count separates improvement from damage. “Before” means the opening already reaches the goal. “After” means it reaches the goal after Pot resolves, with its cost paid and both cards drawn.

#table(columns: (1fr, auto), stroke: none, inset: 5pt,
 table.hline(), table.header([Event or policy], [Success]), table.hline(),
 [Opening already works], [14.996%],
 [Always play Pot first], [21.734%],
 [Pot rescues a failed opening], [9.308%],
 [Pot spoils a working opening], [2.570%],
 [Take a working pair, otherwise Pot], [24.304%], table.hline())

The arithmetic reveals why the last policy wins. Let $B$ denote success before Pot and $A$ success after it. The always-Pot rate is

$ P(A) = P(B) + P(A "and not" B) - P(B "and not" A). $

Using the rounded entries gives $14.996 + 9.308 - 2.570 = 21.734$ percent. The conditional policy never exposes an already successful opening to Pot. Its rate is

$ P(B "or" A) = P(B) + P(A "and not" B). $

That is 24.304%, a gain of 2.570 percentage points over always playing Pot. The gain is exactly the mass of spoiled hands, not a new source of successful draws.

*Proposition 2.* Without interference, take the pair immediately if it is available. Otherwise activating Pot before summoning maximizes the probability of reaching the goal.

*Proof.* A working pair already attains the specified terminal objective, so no other action can improve its success probability above one. For a nonworking hand, a Normal Summon cannot reach the pair by Proposition 1. Spending it leaves no new Normal Summon after Pot. Goblindbergh's effect cannot be stored for a later draw. Rabbit without sufficient targets cannot become a route by drawing or banishing more cards from the deck. Thus Pot before summoning includes every remaining chance to attain the pair. $qed$

The policy uses only the opening hand and the known deck list. It does not inspect the future banish or draw. Writing its event as a union is an accounting identity, not permission to choose a different action after seeing the shuffled deck.

= What survives the cost?

One short calculation prepares the response game. Suppose that the four cards beside Pot are Rabbit, one Warwolf, and two inert cards. There are two Warwolves among the thirty-five unseen cards. If Pot's draw is negated after paying its cost, Rabbit still works exactly when neither of those two wolves was banished.

The ten-card banish leaves twenty-five cards. The two required wolves have uniformly distributed positions among the thirty-five. Their survival probability is

$ binom(25,2) / binom(35,2) = 300/595 = 60/119. $

There is also a useful distinction between joint and marginal probabilities. Averaged over every unseen ten-card banish, the two cards drawn afterward form a uniform pair from the original thirty-five. For any particular physical pair, every allowed banish is a ten-card subset of the other thirty-three cards. The number of such subsets is independent of which pair was named. Consequently all pairs have the same probability.

The marginal draw distribution is therefore the same as drawing two directly. But the draw and the remaining deck are not independent. A drawn Warwolf cannot simultaneously remain a Rabbit target. The first worked example exploits exactly this dependence. Replacing the full state by an “effective hand size” loses it.

= One known interruption

Now give the opponent one Ash Blossom & Joyous Spring. Both players know it is available. It is the only opposing effect that can matter. The opponent wants to prevent the pair. The opening hand and the face-down banished cards remain hidden from the opponent, while activated effects and the field are public.

Ash can negate the effect of Pot that draws from the deck, or Rabbit's effect that Special Summons from the deck. It cannot negate Goblindbergh merely for summoning from the hand. Pot's ten-card banish and Rabbit's self-banish are activation costs. They occur before the opponent responds and are not undone when Ash negates the effect. These distinctions follow the card texts and Konami's #link("https://www.yugioh-card.com/en/play/psct/psct-3/")[explanation of activation conditions, costs, and effects]. The stored rules check is dated December 15, 2026.

First take an already available Goblindbergh pair. Ash cannot prevent it. Otherwise activate Pot. At that public decision, the opponent can stop Pot now or preserve Ash for Rabbit. Passing on Pot does not promise to use Ash on an irrelevant action. It means keeping it for a later Rabbit effect if needed.

Two openings demand opposite replies.

#table(columns: (1fr, auto, auto), stroke: none, inset: 5pt,
 table.hline(), table.header([Cards beside Pot], [Stop Pot], [Save Ash]), table.hline(),
 [Goblindbergh and three inert], [$0$], [$32/119$],
 [Rabbit, Warwolf, two inert], [$60/119$], [$67/595$], table.hline())

With the lone Goblindbergh, stopping Pot leaves no companion. Letting Pot resolve permits drawing any of the five other monsters. Using the uniform-pair result, the chance is

$ 1 - binom(30,2)/binom(35,2) = 160/595 = 32/119. $

The opponent should stop Pot on that hand.

With Rabbit and a Warwolf, stopping Pot spends Ash and leaves the Rabbit route available if both deck wolves survive. Its chance is $60/119$, as derived above. If Ash is saved, Rabbit can be stopped. The player then needs at least one of the two Goblindbergh in the draw, to summon a companion from the hand. Its chance is

$ 1 - binom(33,2)/binom(35,2) = 67/595. $

The opponent should save Ash on that hand. The difference is substantial, but the opponent has not been shown which hand occurred.

= A hidden hand is not a separate decision for every deal

*Proposition 3, using the exact enumeration.* For this deck and information model, the player should take a guaranteed Goblindbergh pair when held and otherwise activate Pot. The opponent's optimal response to Pot is to negate it. The resulting pair probability is 12.779%.

*Proof.* A Goblindbergh pair guarantees success. On every other opening, summoning first cannot force the pair. Rabbit is stopped by Ash. Another Normal Summon cannot produce a pair and exhausts the summon needed after Pot. Thus activating Pot weakly improves the player's chances against either response. Afterward, choose any surviving route.

All Pot activations under this policy present the same public information. The opponent knows that a direct Goblindbergh pair was not taken, but does not know which of the remaining hands is held. The exact enumeration averages each response over those hidden hands, weighted by their physical multiplicities. Including the already successful direct hands, the rates are 12.779% for stopping Pot and 14.196% for saving Ash. Any random mixture is a weighted average of those two rates and cannot be smaller than both. Stopping Pot is therefore optimal. $qed$

The enumeration's full comparison is as follows. Each row includes the direct Goblindbergh successes, which alone account for 6.436% of openings.

#table(columns: (1fr, auto), stroke: none, inset: 5pt,
 table.hline(), table.header([Opponent's policy or information], [Pair rate]), table.hline(),
 [Always stop Pot], [12.779%],
 [Always save Ash for Rabbit], [14.196%],
 [Best reply with hidden opening], [12.779%],
 [Best reply with revealed opening], [7.400%], table.hline())

For the revealed-hand row, the opponent still cannot see deck order or the face-down banish. Only the opening hand is revealed. On each opening, compute the probability after each reply by averaging over the unknown cards. Then take the smaller probability. Finally average over openings.

That order matters. Let $H$ denote the hidden opening and let $s(H)$ and $a(H)$ be the success probabilities if Pot is stopped or allowed, respectively. Restrict the averages below to openings where Pot is activated. The hidden-hand opponent can achieve

$ min(E[s(H)], E[a(H)]). $

The revealed-hand opponent can achieve

$ E[min(s(H),a(H))]. $

For each hand, the minimum is no larger than either entry. Averaging preserves both inequalities, proving

$ E[min(s(H),a(H))] <= min(E[s(H)],E[a(H)]). $

The two worked hands explain why the inequality can be strict. Opposite responses are best on different private states. The 5.379-percentage-point gap in the full table measures the value of concealing the opening in this particular game. Taking another minimum separately after every hidden banish would give the opponent still more information and would compute a third game.

= Verification and a question to try

The numeric evidence is retained in the repository's #link("https://github.com/arclabs561/games/blob/main/yugioh/results/rabbit.md")[exact Rabbit table] and #link("https://github.com/arclabs561/games/blob/main/yugioh/results/rabbit-ash.md")[Ash response table]. The implementation in #link("https://github.com/arclabs561/games/blob/main/yugioh/rabbit.py")[the Rabbit counting module] weights group counts with binomial coefficients. Running `uv run python -m yugioh.rabbit` regenerates those reports. No model run or observed tournament sample underlies these percentages.

The separate physical-card checks in #link("https://github.com/arclabs561/games/blob/main/tests/test_yugioh_targets.py")[the target and response tests] compare the compressed calculation with explicit small-deck outcomes. For the nine-card no-interference case, choosing two cards in hand, two removed, and one drawn gives

$ binom(9,2) binom(7,2) binom(5,1) = 3780 $

physical outcomes. That checks how the program counts. Proposition 1 needs a separate argument from the actions available to a player. Two programs can agree while both misread a card.

The following exact fractions guard the central arithmetic in this document.

#let before = 12334/82251
#let after = 236361/1087541
#let rescued = 911095/9787869
#let spoiled = 83864/3262623
#let policy = 21431/88179
#assert(calc.abs(after - (before + rescued - spoiled)) < 0.0000000001)
#assert(calc.abs(policy - (before + rescued)) < 0.0000000001)
#assert(calc.abs(policy - after - spoiled) < 0.0000000001)

The recorded rates before Pot and after Pot are 12334/82251 and 236361/1087541. The choose-policy rate is 21431/88179. The hidden- and revealed-hand Ash rates are 1250786/9787869 and 724322/9787869. Their common denominator makes the information comparison directly checkable.

*Exercise.* Suppose that the opening beside Pot contains Rabbit and two Warwolves, with no Goblindbergh. Can it succeed before Pot? If Pot resolves and draws Goblindbergh, can it succeed afterward? Assume no Ash.

*Answer.* It fails before Pot because only one Warwolf remains in the deck. After drawing Goblindbergh, Normal Summon it and use its effect to summon Rabbit or a Warwolf from the hand. The draw rescues the hand through a different route. Drawing a third Warwolf instead would not do so. The useful distinction is an available action, not the number of monsters held.

An open extension is to replace the known Ash with a probability that the opponent holds it. The player's choice must then account for both the chance of interruption and what passing or responding reveals. The present theorem does not establish a policy for that extension. Nor does it optimize damage, Extra Deck use, future turns, or duel wins. It establishes a smaller result completely enough to expose a general modeling error. Draw order changes resources, and private information changes which decisions an opponent is allowed to make.
