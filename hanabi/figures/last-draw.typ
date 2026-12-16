#import "@preview/fletcher:0.5.8" as fletcher: node, edge
#set page(width: auto, height: auto, margin: 2pt)
#set text(font: "Libertinus Serif", size: 12pt, fill: rgb("#18181b"))
#set par(leading: .42em)
#let ink = rgb("#164bac")
#let step(pos, body, draw: false) = node(
  pos, align(center, body), width: 124pt, inset: 5pt,
  fill: if draw { rgb("#edf3ff") } else { white },
  stroke: .7pt + if draw { ink } else { rgb("#bbc6da") },
  corner-radius: 3pt,
)
#align(center)[*Can your partner see the blue 5?*]
#v(1pt)
#fletcher.diagram(
  spacing: (10pt, 14pt), edge-stroke: .8pt + ink, mark-scale: 75%,
  node((0, 0), text(fill: ink)[*Yes · in your hand*]),
  node((1, 0), text(fill: ink)[*No · in the deck*]),
  step((0, 1), [*Partner* points out \ your blue 5.]),
  step((1, 1), [*Partner* plays white 5 \ and draws blue 5.], draw: true),
  step((0, 2), [*You* play blue 5 and \ draw the last card.], draw: true),
  step((1, 2), [*You* point out the \ new blue 5.]),
  step((0, 3), [*Partner* plays white 5.]),
  step((1, 3), [*Partner* plays blue 5.]),
  for x in (0, 1) {
    edge((x, 1), (x, 2), "-|>")
    edge((x, 2), (x, 3), "-|>")
  },
)
