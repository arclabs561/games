#import "design.typ": *
#show: study
#set text(size:11pt)
#set par(leading:.44em,spacing:.75em)
#start(15,"Yahtzee","What if they scored 253?")
You have reached the last turn of Yahtzee. This is a game of five dice and a scorecard. On each turn you roll, choose which dice to keep, and may reroll the rest twice. Then you fill one unused scoring box. Different boxes reward different patterns, and each can be used only once.

For this decision you need just two boxes. *Chance* scores the sum of all five dice, whatever their pattern. *Yahtzee* rewards five identical dice with 50 points. If you have already scored those 50, another Yahtzee earns a 100-point bonus under the rules used here.

Your card already holds 230 points, including a scored Yahtzee. Only Chance remains open. You have one reroll left and these dice in front of you.

#align(center)[#grid(columns:5,gutter:7pt,..(1,1,1,1,6).map(n => tile(str(n),w:32pt,h:36pt)))]

Keep the four ones and you are one matching die away from the bonus. Keep the six and you can reroll four low dice to improve Chance.

#ask[Your opponent has finished on 252. You have to beat that score. What would you keep?

Now they check their addition. They actually have 253. Does that change your move?]
#turn(title:"The 104 rolls that changed sides")

Keep the six. You have 230 points plus 6. Your four fresh dice must add up to at least 17 to beat 252. They need 18 to beat 253.

#align(center)[#table(columns:3, align:(left,right,right), inset:(x:7pt,y:4pt),
[Their score],[Keep six],[Keep ones],rule,
[252],[*310*],[216],
[253],[206],[*216*],
[335],[*1*],[0])]
#caption[Outright wins in 1,296 equally likely outcomes. For the ones, we roll one die and count each face 216 times to put the two choices on the same scale.]

Why 104 new ties? Turn each die over. Opposite faces add to seven, so 17 becomes $28-17=11$. Line up eleven dots. Choose three of the ten gaps to cut them into four groups. That gives 120 ways.

A die can’t show seven or eight. A seven leaves 2, 1, 1 in some order. An eight leaves 1, 1, 1. That rules out four ways for each of four dice, leaving $120-16=104$.

Keep four ones instead. Roll a one and you score $230+5+100=335$. Every other roll leaves you between 236 and 240. Your one-in-six chance beats the six at 253, by just ten outcomes.

#section("How do you count a tie?")
Give a tie half credit and the six comes back at 253. Its 206 wins and 104 ties are worth 258 wins. The ones still give 216.

Against 335, a fifth one can only tie. The six can win by rolling four more sixes.

#caption[Each row has a unique winner among all ten keeps.]

#turn(title:"One opponent or a crowd")
Suppose the opponents play independently for their highest average score. You know this strategy but cannot see their scores. A tie does not count as an outright win.

For the same roll and the same card, an exact calculation gives the following chances of beating everyone.

#table(columns:3,[Opponents],[Keep six],[Keep four ones], [One],[51.50%],[47.57%], [Three],[13.83%],[17.86%], [Nine],[0.33%],[7.97%])

Against one opponent, keep the six. Against three or nine, keep the ones. The calculation checks every possible keep, so these choices do not merely win a comparison between two handpicked options.

The reason is that a crowd makes an ordinary score less useful. If a final score beats one opponent with probability $q$, it beats all $m$ independent opponents with probability $q^m$. A score with a one-half chance against one player has only a one-in-512 chance against nine.

The rare finish at 335 survives this pressure much better. To evaluate a keep, compute $q^m$ for each possible final score, then average over the rerolls. Averaging scores themselves answers a different question.

Keep the four ones for the higher average, 254.17 against 250.08. The six wins more often against one unseen opponent in this model. Once their score is on the table, use the score.

#turn(title:"Five fours and two targets")
Imagine a different last turn. Only Chance is open again, but this time your Yahtzee box was scored zero, so no extra Yahtzee bonus is available. You have one reroll left.

#align(center)[#grid(columns:5,gutter:7pt,..range(5).map(_ => tile("4",w:32pt,h:36pt)))]

#ask[You need twenty points from Chance. What should you keep? Now suppose you need twenty-one. Can the same choice be best for both targets?]

For twenty points, simply stop. Five fours guarantee twenty. Any reroll risks a lower sum, because every rerolled die could become a one.

For twenty-one, stopping guarantees failure. Keep four fours and reroll one die. A five or six succeeds, giving a one-third chance. Checking all other keeps shows that none does better for this target.

Yet that reroll reaches twenty only when the new die is four, five or six, a chance of one half. Improving your chance of reaching twenty-one has cost you the certainty of reaching twenty.

Now imagine a graph giving the best chance at every target. Two points on it already require different moves. No one strategy can trace the whole curve.

#caption[The Yahtzee study checks the scorecard, the ordered dice rolls and the distribution of opponents’ scores separately.]
