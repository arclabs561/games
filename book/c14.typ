#import "design.typ": *
#show: study
#set text(size:11pt)
#set par(leading:.44em,spacing:.75em)
#start(14,"Tenzi","The price of looking")
In Tenzi each player starts with ten ordinary dice and races to get all ten showing the same face. Roll, keep matching dice, and reroll the rest as quickly as you can.

The printed rules say to pick a face on the first roll. They leave switching open. Let’s allow it. Before racing, decide when you’ll look for a better group, using only your own dice.

You have four sixes set aside. You roll the remaining six dice and none shows a six. Without looking closely, you could scoop them up and roll again. Or you could check for a larger matching group and switch to it.

#align(center)[#grid(columns:6,gutter:4pt,..(2,2,2,2,2,4).map(n => tile(str(n))))]
#caption[A roll that rewards looking. The five twos beat your four sixes. Keep the twos and return the sixes to play.]

#ask[Given that all six dice missed, how often will looking reveal a group larger than four? Count five alike and six alike separately. Then decide whether you would spend a tenth of a second checking.]

Assume fair, independent dice. Knowing that a die missed six leaves five equally likely faces, so there are $5^6=15,625$ equally likely ordered rolls to consider.
#turn(title:"When is a look worth the time?")
For exactly five alike, choose their face in five ways, the odd die in six ways, and its different face in four ways. This gives $5 times 6 times 4=120$ rolls. All six alike contributes five more. The chance of improving is
$ (120+5)/15625=1/125. $
Once you have five matches, looking cannot help at all. The other five dice can only tie your group. At two or three matches there is more room to improve.

Now give every roll a duration of one second, including collecting matches, and every inspection an extra tenth. Pick a largest group on the first roll. After later rolls, count your matches before deciding whether to inspect the misses.

Of eight rules based only on your match count, checking at two or three gives the shortest mean time. It takes 15.324 seconds against 15.348 for never checking. Against a friend who never checks, it scores 49.778% with half credit for ties.

Suppose you both need twelve rolls and you check once. Your friend finishes in 12 seconds and you in 12.1. A tie becomes a loss. Checking produces more outright wins, too. The extra losses outweigh them.

If each roll instead takes 0.9 or 1.1 seconds on an independent fair coin flip, the same checking rule scores 50.114%. On the one-second clock, the break-even cost of checking at four matches is just 7.66 milliseconds. If you see the better group while scooping up the dice, how much time does looking add? We haven’t timed players.
