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
Ten dice on six faces guarantee at least a pair. Once you have five matches, the other dice can at best tie them. That leaves three counts worth checking, 2, 3 and 4. Check or skip each. That gives $2^3=8$ rules.

Pick a largest group on the first roll. After each new roll, count your matches before deciding whether to inspect the misses. A roll takes one second. A check costs an extra tenth.

Checking at two or three is fastest on average, 15.324 seconds against 15.348 for never checking. If you both need twelve rolls and you check once, though, you lose 12.1 to 12.

Race a friend who never checks. Count ties as half wins. Then let each roll take 0.9 or 1.1 seconds by a fresh fair coin flip.

#align(center)[#table(columns:3,align:(left,right,right),inset:3pt,
[Check at],[Fixed clock],[Coin flip],rule,
[Never],[50.000%],[50.000%],
[Two],[*50.027%*],[50.057%],
[Two or three],[49.778%],[*50.114%*])]

The mean roll time stays put. The best rule changes.

At four matches the break-even cost is 7.66 milliseconds on the fixed clock. Can you look while scooping up the dice? We haven’t timed players.
