#import "design.typ": *
#show: study
#start(7,"Hanabi","Who draws last?")

In Hanabi the cards in my hand face you. I can see yours. We’re trying to build five fireworks together, one pile in each color, from 1 up to 5. Each card played in order scores one point.

Take turns. Play or discard a card and draw a replacement if one remains. Or spend a token on a hint. Name a color or rank and point out *every* card of that kind in your partner’s hand. Nobody draws.

Once the last card is drawn, we each get one more turn. Whoever drew it goes last.

#section("One card left to draw")
We have 23 points and seven of eight hint tokens. With all eight we couldn’t discard. White and blue each need their 5. There’s only one 5 of each color. You see the white 5 in my hand.

#align(center)[#table(columns:3, align:center, [Your hand],[My hand],[Deck],rule,
[Blue 5?],[White 5],[Blue 5?])]

The blue 5 is in one of the two places you can’t see. It’s your turn. Can you make sure we score both points?

#turn(title:"Wait one turn")

Say “five” and point to my white 5. Only two fives remain, and both are playable. I don’t even have to know which color you marked.

The last card is still in the deck. Now it’s my turn, and I can see your hand.

#section("If I see the blue 5")
I say “five” and point to it. You play it and draw the last card. I play my marked five. That’s 25.

#section("If I don’t")
I play my marked five and draw the last card. It has to be the blue 5. You can see it now. On your last turn you tell me “five.” On mine I play it.

#section("What if you discard instead?")
In one constructed game you discard, draw the last card and watch me play the white 5. We’re at 24. Your last hand holds green 2, yellow 1, red 1, white 1 and blue 5. You know all five cards. Which slot holds the blue 5?

All $5! = 120$ orders fit what you’ve seen. Each slot wins in just 24. Go back and give the first clue instead. We score 25 in all 120. These are orders of one hand, not 120 different games we observed.
