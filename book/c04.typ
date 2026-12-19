#import "design.typ": *
#show: study
#show "Q♦": text(fill:rust)[Q♦]
#show "3♦": text(fill:rust)[3♦]
#start(4,"FreeCell","Keep a place for the two")

FreeCell asks you to sort 52 visible cards in eight columns. Only exposed cards can move. A card may rest on a card one rank higher of the other color.

An empty column accepts any card. A free cell holds one card temporarily. The four suit piles, called foundations, grow from ace to king. You win by sending every card home to its foundation. In this model, cards sent home never return.

Usually you have four free cells. Try a position from deal 5319 with only *one*. Nine cards have gone home. The exposed red three can follow them.

#align(center)[#table(columns:3, align:center,
[Column 3],[Column 4],[Column 6],
[Q♦],[J♠ \ 2♣],[3♦])]
#caption[Only three columns are shown. In the middle column, the two covers the jack. The free cell is empty.]

Sending the three home seems like progress. But the black two could rest on it.

#ask[Which would you try first? Can you uncover the jack and move it onto the queen without occupying the free cell?]

#turn(title:"The three is a temporary shelf")

Keep the three. Move 2♣ onto 3♦, then move the newly exposed J♠ onto Q♦. You have rearranged two columns while leaving the only free cell available.

#align(center)[#table(columns:3, align:center,
[Column 3],[Column 4],[Column 6],
[Q♦ \ J♠],[⋯],[3♦ \ 2♣])]
#caption[The dots stand for the rest of column 4. We’ve kept the free cell for the next move.]

Keeping 3♦ permits a checked win in 171 single-card moves from the original deal, including the nine home moves. The line need not be shortest. Earlier in the deal we could have sent 3♦ home and kept 4♥ for 3♣ instead.

The fragments show the local move; the whole deal determines the outcome. Send all ten home instead, and the game is lost. Exhaustive search finds just 20 reachable positions. A separate checker verifies that every legal move stays in this set and none is a win. The club ace never reaches home.

How long should we keep a red three around?

If both black twos were already home, neither could need the red three again. Which lower cards could still need the card you are about to remove?
