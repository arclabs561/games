#import "design.typ": *
#show: study
#start(13,"Erase","Which nine?")

In Erase, you’re trying to get rid of seven cards. Find two in your hand that add to ten and cross them both off. Make ten with a card in the center and cross off just yours. The center card stays. You can use it again as often as you like.

#let hand(ns) = align(center)[#for n in ns [#tile(active:n==9)[#n]#h(3pt)]]
#section("Your hand")
#hand((1,2,3,4,7,8,9))
#section("The center")
#hand((6,7,8,9))

Score one point for each card you have left. After five deals the *lowest* total wins.

Start with the 1. There’s a 9 in your hand and another in the center. Both make ten. Does it matter which one you use?

#ask[Try the deal twice. Keep track of what happens to the 9 you didn’t use.]

#turn(title:"Who else can use that 1?")
Spend it on the center 9 and you strand your own 9. It needs a 1. You’ve used the only one in sight.

Pair the two cards in your hand instead. Then take 2 with 8 and 3 with 7. The center 6 takes care of your 4. Nothing left.

#section("What if we had two ones?")
One could take the 9 in our hand and the other could still use the center. We can always take hand pairs first. Each 9 needs a 1 and no other value does. There’s no advantage in saving either card for somebody else.

The same argument works for each pair of values. Two fives pair with each other. One spare five needs a five in the center.

#section("Where does that rule break?")
Try a fresh deal. Four sixes lie in the center. You’ve used one of them three times to erase three fours. Here’s what remains.

#hand((1,2,7,9))

With pairs, 1 and 9 is the only move. Now let any group add to ten. Give the 1 to the 2 and 7 instead. One card remains instead of two. The 9 has competition.
