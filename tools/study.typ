// The print geometry follows Drive Ya Nuts. The bound edition adds navigation
// below the text block, leaving the center for the paper's own page number.
#import "editions.typ": phone, fitw, html-css

#let study(title: none, game: none, body) = {
  set document(title: title, date: none)
  set page(..if phone {
    (width: 4.4in, height: 7.6in, margin: (x: 0.32in, top: 0.42in, bottom: 0.59in))
  } else {
    (paper: "us-letter", margin: (x: 1.55in, y: 1.1in))
  }, numbering: "1")
  set text(font: "New Computer Modern", lang: "en", size: if phone { 11.6pt } else { 12pt })
  show math.equation: set text(font: "New Computer Modern Math", weight: 400)
  show math.equation.where(block: false): box
  show math.equation.where(block: true): it => if phone { fitw(it) } else { it }
  set par(justify: not phone, leading: if phone { .52em } else { .6em }, spacing: .9em)
  set heading(numbering: "1.")
  show heading: set text(hyphenate: false)
  show heading: set block(above: 1.35em, below: .65em)
  show heading: set par(justify: false, leading: .37em)
  set table(stroke: none)
  show table: set par(justify: false, leading: .42em)
  show table: it => block(breakable: false, it)
  show table: set text(size: if phone { 10.5pt } else { 11pt })
  show figure.caption: set text(size: 10.5pt)
  show figure.caption: set par(justify: not phone, leading: .44em)
  show figure.where(kind: table): set figure.caption(position: top)
  show link: set text(fill: rgb("#006998"))
  show align: it => context if target() == "html" { it.body } else { it }
  context if target() == "html" {
    html.elem("style", html-css)
    html.elem("h1", title)
    html.elem("p", attrs: (class: "subtitle"), game)
  } else {
    block(sticky: true, width: 100%, below: 1.1em)[
      #set par(leading: .4em, spacing: .65em)
      #align(center)[
        #text(size: if phone { 17pt } else { 19pt }, weight: "bold", hyphenate: false, title)

        #emph(game)
      ]
    ]
  }
  body
}
