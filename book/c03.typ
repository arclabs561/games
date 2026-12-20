#import "design.typ": *
#show: study
#set text(size:11pt)
#set par(leading:.45em,spacing:.75em)
#start(3,"Spot It","A picture copied wrong")

In Spot It, two round cards share exactly one picture. You race to name it. The mini-games change who collects cards, but that matching rule stays the same.

Someone copied 55 scanned cards into a list and misread one picture. Each card has eight pictures. Here are five comparisons from the first reading.

#align(center)[#table(columns:(auto,1fr),align:left,
[Cards],[Pictures they share],rule,
[6 and 50],[One-way sign and lightbulb],
[11 and 50],[Lightbulb and target],
[50 and 51],[None],
[50 and 52],[None],
[51 and 52],[Snowman])]

Only one card needs fixing. Which one? One picture must be removed from that card and another put in its place.

#ask[Which card is in every broken pair? Which picture could you remove to repair both double matches? What must replace it?]

#turn(title:"The snowman returns")
Card 50 is in all four broken pairs. Only the lightbulb appears in both double matches. Remove it. Now one picture must give card 50 a match with both 51 and 52. Their only shared picture is the snowman.

Checking the whole list shows that this change repairs twelve pairs. Seven had matched twice and five had lost a match. Look at the scan and you can see the carrot nose. We copied it wrong.

Keep the card numbers and 57 picture names fixed. Two repairs of at most three substitutions each would agree on at least $55-6=49$ cards. The paper proves the hard part. Even 48 common cards force the same full deck.

Within that deck it takes seven substitutions to change one card into another. No damaged card can be within three of both.

#section("Could Triplet stall?")
Nine cards are face up. I’d like to borrow a tenth. You can leave it face down. We want three face-up cards sharing a picture. Suppose there’s no triple. Each card matches the other eight with eight different pictures. Every picture in sight occurs twice.

The unseen card must match all nine, but each picture on it accounts for two matches or none. You can’t get nine that way.

#ask[Put a different picture on each of the 36 pairs of cards, just on those two cards. Every pair matches. Where’s the triple? What happened to our tenth card?]
