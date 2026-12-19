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

You’ve also done something harder to spot. The last card is still in the deck, and now it’s my turn. I can see your hand.

#section("If I see the blue 5")
I say “five” and point to it. You play it and draw the last card. I play my marked five. That’s 25.

#section("If I don’t")
I play my marked five and draw the last card. It has to be the blue 5. You can see it now. On your last turn you tell me “five.” On mine I play it.

#section("How much did that pause buy?")
In a constructed game history, discarding here leaves a final guess. You know exactly *which* five cards you hold. But all $5! = 120$ orders fit your entire history, and only one slot wins.

Replaying those 120 deals from this earlier turn, the first clue saves them all. This proves a possible trap, not how often teams fall into it.
