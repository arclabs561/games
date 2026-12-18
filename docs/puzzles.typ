#import "/tools/editions.typ": phone, visb, html-css
#context if target() == "html" { html.elem("style", html-css) }
#set document(title: "Five puzzles to try", date: none)
#let ink = rgb("#1a2538")
#let blue = rgb("#234f98")
#let rust = rgb("#ab411e")
#let hair = rgb("#b5c4d6")
#let small(body, size: 10pt, color: blue) = text(
  font: "New Computer Modern", weight: "bold", size: size, fill: color,
  tracking: 0.045em, body)
#set page(..if phone { (width: 306pt, height: 552pt, margin: (x: 23pt, top: 29pt, bottom: 44pt)) }
  else { (paper: "us-letter", margin: (x: 1.28in, top: 0.98in, bottom: 0.98in)) },
  footer: context {
    let n = counter(page).get().first()
    if n > 1 {
      small(link(<contents>)[Contents], color: blue)
      h(1fr)
      small(str(n), color: ink)
    }
  })
#set text(font: "Libertinus Serif", fill: ink, size: if phone { 15.5pt } else { 13pt },
          hyphenate: false, lang: "en")
#set par(leading: 0.56em, spacing: 1em)
#import "@preview/cmarker:0.1.10"
#show heading: set text(size: if phone { 21pt } else { 24pt })
#show heading: set par(leading: 0.25em)
#show heading: set block(above: 8pt, below: 12pt)
#show strong: set text(fill: rust)
#let turn() = context if target() != "html" { pagebreak() }

// Only the opening puzzles have a hint, an answer and a final link to a study.
#let intro = read("/QUESTIONS.md").split("\n# Worked examples").first()
#let puzzles = intro.split("\n## ").slice(1).map(entry => {
    let (game, part) = entry.trim().split("\n\n### ")
    let (title, ..blocks) = part.split("\n\n")
    let (question, hint, answer) = blocks.join("\n\n").split("<details>")
    let inside(s) = s.split("</summary>").last().split("</details>").first().trim()
    (game: game, title: title, question: question.trim(), hint: inside(hint),
      answer: inside(answer).split("\n\n[").first(), dest: label(lower(game).replace(" ", "-")))
  })
#assert.eq(puzzles.len(), 5)

#let deal(rows, game) = {
  if game in ("Boggle", "Mastermind") {
    let dice = game == "Boggle"
    let words = rows.join(" ").split(regex("\s+"))
    set text(size: if dice and phone { 11pt } else { 15pt }, weight: 600)
    grid(columns: (1fr,) * if dice { 4 } else { 3 }, gutter: 3pt,
      ..words.map(w => block(width: 100%, stroke: 0.6pt + hair, inset: (y: 8pt), align(center, w))))
  } else {
    grid(columns: (auto, 1fr), gutter: 6pt, align: horizon,
      ..rows.map(row => {
        let (who, hand) = row.split(regex("   +"))
        (small(who), hand.split(regex("\s+")).map(card =>
          box(width: 1.4em, inset: (y: 3pt), stroke: 0.6pt + hair, align(center, card))
        ).join(h(3pt)))
      }).flatten())
  }
}
#let render(s, game) = {
  for part in s.split("\n\n") {
    if part.starts-with("```text") {
      visb(deal(part.split("\n").slice(1, -1), game))
    } else if part.starts-with("|") {
      let rows = part.split("\n").map(row => row.split("|").slice(1,-1).map(cell => cell.trim()))
      let line = table.hline(stroke: 0.6pt + hair)
      set text(size: if phone { 12.5pt } else { 12pt })
      table(columns: if rows.first().len() == 2 { (auto, 1fr) } else { (auto, 1.1fr, 1fr) },
        stroke: none, inset: 4pt, line, table.header(..rows.first().map(strong)),
        line, ..rows.slice(2).flatten(), line)
    } else {
      cmarker.render(part, set-document-title: false, heading-labels: none)
    }
    parbreak()
  }
}

= Five puzzles to try <contents>

#if phone [
  Pick a puzzle. Swipe once for the answer or tap *See hints* for a clue.
] else [
  Cover the bottom half of each page while you play.
]

#for (i, p) in puzzles.enumerate() {
  v(if phone { 13pt } else { 18pt })
  link(p.dest)[
    #small(upper(p.game)) #h(1fr) #small(str(if phone { 2*i+2 } else { i+2 }), color: ink) \
    #text(size: 15pt, p.title)
  ]
}
#for p in puzzles {
  turn()
  small(upper(p.game))
  [#heading(level: 1, p.title)#(p.dest)]
  render(p.question, p.game)
  if phone {
    v(13pt)
    small(link(<hints>)[See hints])
    turn()
    small(upper(p.game) + "   /   ANSWER", color: rust)
    v(7pt)
  } else {
    v(1fr)
    line(length: 100%, stroke: 0.6pt + hair)
    [#small[Hint] #h(4pt) #p.hint]
    parbreak()
    small[Answer]
    parbreak()
  }
  {
    set text(size: 14.3pt) if phone
    render(p.answer, p.game)
  }
}
#if phone {
  turn()
  [= Hints <hints>]
  for p in puzzles {
    v(4pt)
    link(p.dest, small(upper(p.game)))
    parbreak()
    p.hint
    parbreak()
  }
}

// A spill would put the next answer on the wrong side of a page turn.
#context if target() != "html" {
  assert.eq(counter(page).final().first(), if phone { 12 } else { 6 })
}
