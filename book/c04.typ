#import "design.typ": *
#import "assets/arrow.typ": arrow
#show: study
#show "Q♦": text(fill:rust)[Q♦]
#show "3♦": text(fill:rust)[3♦]
#let tableau(step) = {
  let stack(cards, active: false) = box(width: 46pt, height: 31pt + 18pt * (cards.len() - 1), {
    for (i, card) in cards.enumerate() {
      let moved = active and i == cards.len() - 1
      place(top + left, dy: 18pt * i, rect(width: 46pt, height: 31pt, radius: 3pt,
        stroke: if moved { 1pt + sea } else { .7pt + hair },
        fill: if moved { tint } else { white },
        inset: (x: 6pt, y: 3pt), text(size: 12pt, weight: "bold", card)))
    }
  })
  align(center, box(width: 218pt, height: if step == 0 { 84pt } else { 49pt }, {
    let offset = if step == 0 { 17pt } else { 0pt }
    if step == 0 {
      for (i, n) in (3, 4, 6).enumerate() {
        place(top + left, dx: i * 86pt, text(size: 10.5pt)[Column #n])
      }
    }
    place(top + left, dy: offset,
      stack(if step == 2 { ("Q♦", "J♠") } else { ("Q♦",) }, active: step == 2))
    place(top + left, dx: 86pt, dy: offset, stack(("9♠", "J♠", "2♣").slice(0, 3 - step)))
    place(top + left, dx: 172pt, dy: offset,
      stack(if step == 0 { ("3♦",) } else { ("3♦", "2♣") }, active: step == 1))
    if step == 1 { arrow((139pt, 33pt), (165pt, 33pt), sea) }
    if step == 2 { arrow((79pt, 33pt), (53pt, 33pt), sea) }
  }))
}
#start(4,"FreeCell","Keep a place for the two")

FreeCell asks you to sort 52 visible cards in eight columns. Only exposed cards can move. A card may rest on a card one rank higher of the other color.

An empty column accepts any card. A free cell holds one card temporarily. The four suit piles, called foundations, grow from ace to king. You win by sending every card home to its foundation. In this model, cards sent home never return.

Usually you have four free cells. Try a position from deal 5319 with only *one*. Nine cards have gone home. The exposed red three can follow them.

#tableau(0)
#caption[Only the ends of three columns are shown. The two covers the jack. The free cell is empty.]

Send the three home and it stays there. Where will you put the two?

#ask[Can you uncover the jack and move it onto the queen without occupying the free cell?]

#turn(title:"The three is a temporary shelf")

Keep the three. Move 2♣ right onto 3♦.

#tableau(1)

Now move J♠ left onto Q♦. The free cell is still empty.

#tableau(2)

Our program parked the two in the free cell, moved the jack, then put the two on the three. You saved it a move. Following the rest of its winning line takes 170 moves in all, counting the first nine. There may be a shorter way.

Send all ten home and you have *one decision left*. Which of the eight exposed cards goes into the free cell?

Try 2♣. You can still put J♠ on Q♦. Then 8♥ goes on 9♠. Both red threes are home. Where can the two go?

Every choice leads to a forced line. Two choices end play immediately. The longest line gives you three more moves. The paper gives all eight lines, short enough to check by hand.
