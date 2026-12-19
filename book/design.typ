#let games = json("catalog.json")
#let ink = rgb("#101014")
#let sea = rgb("#006998")
#let rust = rgb("#ab470c")
#let gray = rgb("#303237")
#let hair = rgb("#a6adb2")
#let tint = rgb("#e8f3f9")
#let study(body) = {
  set page(width: 4.4in, height: 7.6in, margin: (x: .32in, top: .42in, bottom: .58in))
  set text(font: "New Computer Modern", fill: ink, size: 12pt, lang: "en", hyphenate:false)
  show math.equation: set text(font: "New Computer Modern Math", weight:400)
  show math.equation.where(block: false): box
  set par(justify: false, leading: .60em, spacing: 1em)
  set table(stroke:none, inset:(x:4pt,y:4.5pt))
  show table: set par(justify:false, leading:.42em)
  show table.cell.where(y:0):set text(weight:"semibold")
  show link: set text(fill:sea)
  show figure.caption: set text(size:10.5pt)
  show figure.caption: set par(justify:false,leading:.46em)
  set block(breakable: false)
  body
}
#let start(n,name,title) = {
  assert.eq(games.at(n - 1).name, name)
  align(center)[#set par(leading:.48em)
    #text(size:18pt,weight:"bold",title)
    #v(-2pt)
    #text(size:12pt,style:"italic")[Chapter #n. #name]]
  v(5pt)
}
#let section(title) = block(above:13pt,below:10pt,sticky:true)[#set par(leading:.38em)
  #text(size:15.3pt,weight:"bold",title)]
#let turn(title:none) = {
  pagebreak()
  if title!=none {section(title)}
}
#let caption(body) = block(above:6pt,below:9pt)[#set par(leading:.44em)
  #text(size:10.5pt,fill:gray,body)]
#let tile(body,w:22pt,h:27pt,active:false) = box(width:w,height:h,
  radius:2pt,fill:if active {tint} else {white},stroke:.65pt+if active {sea} else {ink},
  align(center+horizon,text(weight:"bold",size:12pt,fill:if active {sea} else {ink},body)))
#let rule = table.hline(stroke:.55pt+gray)
#let ask(body) = block(inset:(left:9pt,top:6pt,bottom:6pt,right:5pt),above:12pt,below:10pt,fill:rgb("#f1f3f4"),stroke:(left:.9pt+gray))[#set par(leading:.5em)
  #body]
