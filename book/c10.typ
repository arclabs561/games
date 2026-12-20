#import "design.typ": *
#show: study
#set text(size:11.5pt)
#set par(leading:.52em,spacing:.85em)
#start(10,"Egyptian Ratscrew","Win every slap. Play forever.")

Take turns laying cards from your hand into a shared pile. Slap a pair, or a sandwich such as 2–4–2, and you win the pile. Does winning every slap guarantee you’ll win the game?

Try this small deal, top card first. You lead.

#align(center)[#table(columns:2,[Your hand],[Their hand],rule,[J 2 4 6 7],[2 3 5 J])]

A jack gives the other player one try to answer with a jack. If they fail, the challenger takes the pile. A slap overrides the challenge. Whoever slaps first takes the pile. Put each captured pile under your hand in the order played, then lead again. A player with no cards can still slap back in.

We stop when only one player holds cards and no challenge is open.

#section("The first sandwich")
After fifteen plays, the pile is 2–4–2. One hand holds J 3, the other 5 6 J 7. Leave the pile where it is. Who should win this slap?

#turn(title:"Either way, we come back")
Call the hands *short* and *long*. Follow the #link("https://github.com/arclabs561/games/blob/main/egyptian_ratscrew/nine-cards.md")[two lines of play] to the next slap.

#align(center)[#table(columns:3,[Slap winner],[Plays],[Next pile],rule,[Short hand],[35],[2 4 2],[Long hand],[57],[2 4 2])]

Both routes exchange the hands’ roles. There is another short hand with a jack and one ordinary card, another long hand with a jack and three ordinary cards, and the same sandwich waiting to be claimed.

The four ordinary cards may have traded names. Each occurs once, so their names cannot create a pair or sandwich. Neither route passes a finish or an earlier slap. We have returned to the same problem.

*Every choice of slap winners keeps this deal going forever.*

Win every slap yourself and the gaps alternate 35 and 57. Now give every slap to the short hand. Each player wins half the slaps, 35 plays apart. Give them all to the long hand and each player still wins half, 57 plays apart.

#caption[Add slaps on four consecutive ranks: the first slap comes at card 6, on 2–3–4–5. The original leader can win that slap and a pair of jacks to finish at card 14—under our stopping rule. Require collection of the table too, and the next card offers another slap. The nine-card trap depends on the rules; the 52-card question remains open.]

#turn(title:"Two safe turns")
Now shuffle *2 2 3 3 J Q* and deal three cards to each player. Use the same collection and slap rules. A queen allows two tries to answer with a face card. At each slap, choose the winner by an independent fair coin.

This deck eventually finishes with probability one. But its late endings have a peculiar rhythm.

#align(center)[#table(columns:4,[Card],[98],[99],[100],rule,[Ending chance],[4/19],[0],[0])]
#align(center)[#table(columns:4,[Card],[101],[102],[103],rule,[Ending chance],[1/5],[1/8],[2/21])]
#caption[Each chance is conditional on reaching that card. The six values repeat forever, beginning at card 20.]

If we are still playing after card 99, card 100 is safe. Card 101 ends one fifth of the games that reach it.

Start with 38 games that reach card 98. How many would you expect to survive through card 103?

#turn(title:"Why six plays?")
The expected counts are 30, 30, 30, 24, 21 and 19. Two safe turns, yet exactly half the games survive on average.

Why should the next six cards do the same? We tracked every deal, splitting its probability in half at each slap. At play 25 each unfinished position has exactly half its probability at play 19. Starting with half as much leaves half as much after every later step.

Condition on survival and that common half cancels. The mixture of surviving positions repeats every six plays. So does the risk of ending on the next card.

After card 99, fourteen positions remain possible. In all of them the next player has at least two cards. They cannot run out on card 100.

If card 100 is a jack, however, their opponent has only a 2 or a 3. The challenge fails on 101 and the game ends. These jack positions hold exactly one fifth of the surviving probability.

#section("Will we ever see this?")
Only one deal in 786,432, on average, survives past 99 plays. An ordinary simulation can easily miss the rhythm. Exact arithmetic reveals a pattern that persists forever in games we would rarely encounter.

#caption[#link("https://github.com/arclabs561/games/tree/main/egyptian_ratscrew")[Read the traces, exact fractions and rule assumptions.]]
