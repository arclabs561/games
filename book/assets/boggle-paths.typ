#import "arrow.typ": arrow
// Chapters and papers use the same numbered squares, starting at zero in the top left.
#let examples = json("boggle.json")
#let (roll, cup, cake) = (examples.roll, examples.cup, examples.cake)
#let blue = rgb("#005f89")

// A dot leaves a square unplayable. Each arrow runs between the margins of two letters.
#let board(letters, columns, word, paths, side: 29pt, gap: 6pt) = {
  let faces = letters.clusters()
  let rows = faces.len() / columns
  assert.eq(calc.rem(faces.len(), columns), 0)
  let col(i) = calc.rem(i, columns)
  let row(i) = calc.floor(i / columns)
  let step = side + gap
  let starts = paths.map(p => p.first())
  let live = paths.flatten()
  let edges = ()
  for path in paths {
    assert(path.all(i => i >= 0 and i < faces.len() and faces.at(i) != "."))
    assert.eq(path.dedup().len(), path.len(), message: "A word cannot reuse a die")
    assert.eq(path.map(i => faces.at(i)).join(), word)
    for (a, b) in path.windows(2) {
      assert.eq(calc.max(calc.abs(col(b) - col(a)), calc.abs(row(b) - row(a))), 1,
        message: "Boggle steps must be adjacent")
      edges.push((a, b))
    }
  }
  box(width: columns * step - gap, height: rows * step - gap, {
    for (i, face) in faces.enumerate() {
      if face == "." { continue }
      let active = i in live
      let start = i in starts
      place(top + left, dx: col(i) * step, dy: row(i) * step,
        rect(width: side, height: side, radius: side * 0.1,
          stroke: if active { 0.85pt + blue } else { 0.6pt + rgb("#909ca3") },
          fill: if start { blue } else if active { rgb("#e1f2fa") } else { white },
          align(center + horizon, text(face, size: side * 0.51,
            weight: if active { "bold" } else { "regular" },
            fill: if start { white } else if active { blue } else { rgb("#252e34") }))))
    }
    // Shared tails (the A to T step of EAT) need only one arrow.
    let middle(i) = (side / 2 + col(i) * step, side / 2 + row(i) * step)
    for (a, b) in edges.dedup() {
      arrow(middle(a), middle(b), blue, inset: side * 0.34,
        head: calc.max(4pt, side * 0.18), outline: 1.1pt)
    }
  })
}

#let forks = grid(columns: 2, column-gutter: 25pt, row-gutter: 7pt, align: center,
  board("T.A.E.E..", 3, "TEA", ((0, 4, 2),), side: 26pt),
  board("E.E.A.T..", 3, "EAT", ((0, 4, 6), (2, 4, 6)), side: 26pt),
  [One path for TEA], [Two paths for EAT])

// Turn at the second C. Reading the second row left to right would skip two columns.
#let classic(dice: examples.classic) = {
  assert.eq(dice.dedup().len(), 7)
  let letters = "CUPCAKE"
  let die(i) = {
    let face = letters.at(i)
    assert(dice.at(i).contains(face))
    box(width: 51pt, height: 32pt, radius: 3pt, fill: rgb("#e1f2fa"), stroke: .6pt + blue,
      align(center + horizon, grid(columns: 1, row-gutter: 2pt, align: center,
        text(face, size: 13pt, fill: blue, weight: "bold"), text(dice.at(i), size: 9.6pt))))
  }
  set text(font: "New Computer Modern", size: 13pt, fill: blue)
  grid(columns: (51pt, 15pt, 51pt, 15pt, 51pt, 15pt, 51pt), rows: (32pt, 19pt, 32pt),
    align: center + horizon,
    die(0), [→], die(1), [→], die(2), [→], die(3),
    [], [], [], [], [], [], [↓],
    [], [], die(6), [←], die(5), [←], die(4))
}
