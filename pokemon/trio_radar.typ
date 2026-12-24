#let radial(names, data, limit, rings, accent, wash, percent:false) = {
  let n = names.len()
  assert(n in (5,6) and data.len() == n and data.all(v => v >= 0 and v <= limit))
  let grid-ink = rgb("#78a6a4")
  let ink = rgb("#143644")
  let at(i, v) = {
    let a = (360 / n * i - 90) * 1deg
    (85pt + calc.cos(a) * 41pt * v, 60pt + calc.sin(a) * 41pt * v)
  }
  let ring(v) = range(n).map(i => at(i,v))
  let points = data.enumerate().map(((i,v)) => at(i,v/limit))
  block(width:170pt,height:120pt,fill:rgb("#f7faf1"),{
    set text(size:11.8pt, font:"New Computer Modern",fill:ink,weight:"bold",hyphenate:false)
    let draw(body) = place(top + left, body)
    draw(polygon(..ring(1),fill:rgb("#d9f1e5"),stroke:1pt+grid-ink))
    draw(polygon(..points,fill:wash))
    for v in range(1,rings) {draw(polygon(..ring(v/rings),stroke:.52pt+grid-ink))}
    for i in range(n) {
      draw(line(start:at(i,1),end:at(i,0),stroke:.65pt+grid-ink))
    }
    draw(polygon(..points,stroke:1.9pt+accent))
    for (x,y) in points {
      place(top+left,dx:x - 2.2pt,dy:y - 2.2pt,rect(width:4.4pt,height:4.4pt,fill:ink))
    }
    for (i,t) in names.enumerate() {
      let y = if n == 5 {(2pt,34pt,89pt,89pt,34pt)} else {(2pt,26pt,67pt,108pt,67pt,26pt)}
      let x = if n == 5 {(40pt,126pt,116pt,10pt,0pt)} else {(40pt,126pt,126pt,40pt,0pt,0pt)}
      let long = i == 0 or (i == 3 and n == 6)
      let v = data.at(i)
      let value = if percent {if v < 100 and v > 99.94 {"<100%"} else {str(calc.round(v,digits:1))+"%"}} else {str(v)}
      let label=if long {t+" "+value} else {t+"\n"+value}
      place(top+left,dx:x.at(i),dy:y.at(i),block(width:if long {90pt} else {44pt}, {
        set text(size:if percent or n == 5 {10.8pt} else {11.8pt})
        set par(leading:3pt)
        align(center,text(label))
      }))
    }
  })
}
#let route(counts) = {
  assert(counts.len() == 7 and counts.at(5) > 0)
  let rates = range(6).map(i => 100 * counts.at(i+1) / counts.at(i))
  radial(("1–7","8–14","15–21","22–28","29–34","Anabel"),rates,100,5,rgb("#006757"),rgb("#8be3bf"),percent:true)
}
#let defense(names, counts) = radial(names,counts,3,3,rgb("#483077"),rgb("#c7bdf6"))
// Input follows the stat order in stat_goals.py. Speed faces HP across the wheel.
#let wheel(values, limit: 250, accent: rgb("#00745f"), wash: rgb("#8be3bf")) = {
  let names = ("HP", "Atk", "Def", "Spe", "SpD", "SpA")
  let data = (0, 1, 2, 5, 4, 3).map(i => values.at(i))
  radial(names, data, limit, 5, accent, wash)
}
