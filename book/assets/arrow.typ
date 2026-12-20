// Draw in the enclosing box, with an optional white outline across a tile border.
#let arrow(start, end, color, inset: 0pt, head: 5pt, outline: 0pt) = {
  let (x, y) = start
  let (dx, dy) = ((end.first() - x) / 1pt, (end.last() - y) / 1pt)
  let length = calc.sqrt(dx * dx + dy * dy)
  let (ux, uy) = (dx / length, dy / length)
  let point(t, normal: 0pt) = (x + t * ux - normal * uy, y + t * uy + normal * ux)
  let tip = length * 1pt - inset
  assert(tip - inset > head)
  let layers = if outline > 0pt { ((white, outline),) } else { () }
  for (paint, halo) in layers + ((color, 0pt),) {
    place(top + left, line(start: point(inset), end: point(tip - head / 2),
      stroke: (paint: paint, thickness: 1.6pt + halo * 2, cap: "round")))
    place(top + left, polygon(fill: paint, point(tip + halo),
      point(tip - head, normal: head * 0.62 + halo),
      point(tip - head, normal: -head * 0.62 - halo)))
  }
}
