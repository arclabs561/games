// A figure has one drawing. SVG crops to its contents and the book adds a caption.
#let sheets = json(bytes(sys.inputs.figures))
#let web = sys.inputs.edition == "svg"
#let phone = sys.inputs.edition != "print"
#let ink = rgb("#191c20")
#let blue = rgb("#00725f")
#let gray = rgb("#455663")
#let faint = rgb("#86949c")
#let red = rgb("#9a432b")
#set document(title: "Pokémon · Battle studies", date: none)
#set page(..if web {
  (width: 272pt, height: auto, margin: 0pt, fill: none)
} else if phone {
  (width: 4.4in, height: 7.6in, margin: (x: .32in, top: .42in, bottom: .59in), numbering: "1")
} else {
  (paper: "us-letter", margin: (x: 1.55in, y: 1.1in), numbering: "1")
})
#set text(font: "New Computer Modern", fill: ink, size: if phone { 11.6pt } else { 12pt }, lang: "en", hyphenate: false)
#set par(justify: false, leading: 0.35em, spacing: 0pt)
#set block(above: 0pt, below: 0pt)
#let rule() = line(length: 100%, stroke: .6pt + ink)
#let track(p, row) = layout(size => {
  let w = size.width - 10pt
  let at(x) = 5pt + w * ((x - p.lo) / (p.hi - p.lo))
  let color = if row.value < 0 { red } else { blue }
  let mark(x, y, body) = place(top + left, dx: at(x), dy: y, body)
  let dot(x, y, r, fill, border) = mark(x, y, move(dx: -r, dy: -r, circle(radius: r, fill: fill, stroke: border)))
  let vertical(x, stroke) = mark(x, 0pt, line(end: (0pt, 13pt), stroke: stroke))
  let segment(a, b, stroke) = mark(a, 6.5pt, line(end: (at(b) - at(a), 0pt), stroke: stroke))
  block(width: 100%, height: 13pt, {
    segment(p.lo, p.hi, .45pt + faint)
    for n in range(5) {
      mark(p.lo + (p.hi - p.lo) * n/4, 4pt, line(end:(0pt, 5pt), stroke:.45pt + faint))
    }
    if row.interval != none {
      let (l,h) = row.interval
      segment(l,h,1.6pt + ink)
      for x in (l,h) { mark(x, 3pt, line(end:(0pt, 7pt), stroke:1pt + ink)) }
      dot(row.value,6.5pt,3.3pt,color, .75pt + white)
    } else if row.start != none {
      segment(row.start,row.value,1.6pt + ink)
      dot(row.start,6.5pt,4pt,white,1.1pt + ink)
      dot(row.value,6.5pt,2.9pt,blue,none)
    } else if row.dots != none {
      for (i,x) in row.dots.enumerate() {
        dot(x, (2 + calc.rem(i, 3) * 4.5)*1pt,1.65pt,gray,none)
      }
      dot(row.value,6.5pt,3.6pt,color,.85pt + white)
    } else if row.value != 0 {
      segment(0,row.value,5.3pt + color)
    }
    if p.reference != none {
      vertical(p.reference, (dash: "dashed", paint: ink, thickness: 1pt))
    } else if p.lo < 0 and p.hi > 0 {vertical(0, .7pt + ink)}
  })
})
#let panel(p) = {
  block(text(size: if web {13.1pt} else {12pt},weight:"bold",p.heading))
  if p.key != "" {v(4pt);block(text(if web {11.6pt} else {10.9pt},fill:gray,p.key))}
  v(5pt)
  let unit = p.unit.trim()
  let suffix = if unit in ("", "%") {unit} else {" " + unit}
  let tick(x) = text(if web {11.5pt} else {10.6pt}, fill:gray, str(calc.round(x, digits: 3)).replace("-", "−") + suffix)
  for r in p.rows {
    v(if web {7.5pt} else {5pt})
    grid(columns:(1fr,auto),column-gutter:3pt,align:(left,right),text(if web {12.6pt} else {11.6pt},r.label),text(if web {12.6pt} else {11.6pt},weight:"semibold",r.text))
    v(if r.dots != none {3pt} else {1pt})
    track(p,r)
  }
  v(1pt)
  grid(columns:(1fr,1fr,1fr),align:(left,center,right),tick(p.lo),tick((p.lo+p.hi)/2),tick(p.hi))
}
#let matrix(p) = {
  text(size: if web {13.1pt} else {12pt},weight:"bold",p.heading)
  v(3pt)
  let stats = p.fractions != none
  let cells = ()
  for (i,row) in p.cells.enumerate() {
    for (j,s) in row.enumerate() {
      let cell = text(if web {12pt} else {11pt},s)
      if stats and j>0 {
        let f = p.fractions.at(i).at(j - 1)
        cells.push(block(width:100%,{
          align(center,cell)
          if f > 0 {v(2.3pt); align(left,line(length:f*100%, stroke:1.7pt+blue))}
        }))
      } else {cells.push(cell)}
    }
  }
  let counts = p.columns == ("What counts", "Tried", "Possible")
  let trial = p.columns == ("Choice", "New lead", "Wins")
  table(columns:if stats {(auto,)+(1fr,)*(p.columns.len()-1)} else if counts {(1fr,auto,auto)} else if trial {(26%,54%,20%)} else {(27%,25%,48%)},
    inset:(x:if counts {4pt} else {1pt},y:if stats {2.4pt} else if counts {5pt} else {3pt}),stroke:none,
    align:(x,y)=> if x==0 {left} else if counts {right} else if stats {center} else {left},
    fill:(x,y)=>if (counts or trial) and calc.odd(y) {rgb("#e5f2ed")} else {none},
    table.hline(stroke:.5pt+ink),
    ..p.columns.map(s=>text(size:if web {11.6pt} else {10.5pt},weight:"bold",s)),
    table.hline(stroke:.45pt+faint),
    ..cells,table.hline(stroke:.5pt+ink))
}
#let chart(f) = {
  for (i,p) in f.panels.enumerate() {
    if i > 0 {v(13pt)}
    if "rows" in p {panel(p)} else {matrix(p)}
  }
}
#for (i,f) in sheets.enumerate() {
  if i>0 {pagebreak()}
  if web {
    block(width:100%,inset:(x:1pt,y:3pt),chart(f))
  } else {
    grid(columns:(42pt, 1fr),align:horizon,
      block(width:100%,inset:4pt,fill:rgb("#ffcf53"),align(center,text(10.5pt,weight:"bold",fill:rgb("#123845"),f.id))),
      block(width:100%,inset:4pt,fill:rgb("#123845"),text(10.5pt,weight:"bold",fill:white,"Pokémon   /   "+f.topic)))
    v(8pt)
    heading(numbering:none, level:1, text(15pt,weight:"bold",f.title))
    v(10pt)
    rule()
    v(8pt)
    chart(f)
    v(5pt)
    rule()
    v(7pt)
    block(text(11pt, f.caption))
    v(6pt)
    block(text(10pt, fill:gray, f.sample))
  }
}
