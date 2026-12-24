// Input follows the stat order in stat_goals.py. Speed faces HP across the wheel.
#let wheel(values, limit: 250, accent: rgb("#00745f"), wash: rgb("#8be3bf")) = {
  assert(values.len() == 6 and values.all(v => v >= 0 and v <= limit))
  let grid-ink = rgb("#78a6a4")
  let ink = rgb("#143644")
  let names = ("HP", "Atk", "Def", "Spe", "SpD", "SpA")
  let data = (0, 1, 2, 5, 4, 3).map(i => values.at(i))
  let at(i, v) = {
    let a = (60 * i - 90) * 1deg
    (85pt + calc.cos(a) * 41pt * v, 60pt + calc.sin(a) * 41pt * v)
  }
  let ring(v) = range(6).map(i => at(i,v))
  let points = data.enumerate().map(((i,v)) => at(i,v/limit))
  block(width:170pt,height:120pt,fill:rgb("#f7faf1"),{
    set text(size:11.8pt, font:"New Computer Modern",fill:ink,weight:"bold",hyphenate:false)
    let draw(body) = place(top + left, body)
    draw(polygon(..ring(1),fill:rgb("#d9f1e5"),stroke:1pt+grid-ink))
    draw(polygon(..points,fill:wash))
    for v in (.2,.4,.6,.8) {draw(polygon(..ring(v),stroke:.52pt+grid-ink))}
    for i in range(3) {
      draw(line(start:at(i,1),end:at(i+3,1),stroke:.65pt+grid-ink))
    }
    draw(polygon(..points,stroke:1.9pt+accent))
    for (x,y) in points {
      place(top+left,dx:x - 2.2pt,dy:y - 2.2pt,rect(width:4.4pt,height:4.4pt,fill:ink))
    }
    for (i,t) in names.enumerate() {
      let y = (2pt,26pt,67pt,108pt,67pt,26pt).at(i)
      let x = (50pt,126pt,126pt,50pt,0pt,0pt).at(i)
      let label=if i in (0,3) {t+" "+str(data.at(i))} else {t+"\n"+str(data.at(i))}
      place(top+left,dx:x,dy:y,block(width:if i in (0,3) {70pt} else {44pt}, {
        set par(leading:3pt)
        align(center,text(label))
      }))
    }
  })
}
