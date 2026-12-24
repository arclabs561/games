#import "trio_radar.typ": wheel
#let mode = sys.inputs.edition
#let data = json(bytes(sys.inputs.guide))
#let phone = mode == "phone"
#let ink = rgb("#123845")
#let leaf = rgb("#006757")
#let sun = rgb("#ffcf53")
#let mint = rgb("#acf0ce")
#let paper = rgb("#fffdf3")
#let sea = rgb("#438b84")
#set document(title: "Battle Tower · Fifty trios", date: none)
#set text(font:"New Computer Modern",size:11.2pt,fill:ink,lang:"en",hyphenate:false)
#set par(leading:3.6pt,spacing:0pt)
#set block(above:0pt,below:0pt)
#set page(..if mode == "charts" {
  (width:170pt,height:120pt,margin:0pt,fill:none)
} else if phone {
  (width:352pt,height:570pt,margin:14pt,fill:paper)
} else {
  (paper:"us-letter",flipped:true,margin:(x:45pt,y:32pt),fill:paper)
})
#let sprite(m) = align(center,[
  #image(bytes(data.pictures.at(m.species)),format:"png",width:68pt,height:68pt,scaling:"pixelated")
  #v(1pt)
  #text(weight:"bold",size:12.6pt,m.species)
])
#let profile(m) = block(width:100%,[
  #grid(columns:(135pt,1fr),column-gutter:8pt,align:horizon,
    scale(79%,reflow:true,wheel(m.stats)),
    [
      #text(weight:"bold",size:13pt,m.species)
      #v(3pt)
      #text(size:10.7pt,fill:leaf,weight:"bold",m.item)
      #v(4pt)
      #text(size:10.6pt,m.nature + " · " + m.ability)
      #v(4pt)
      #text(size:10.7pt,m.moves.join(" / "))
    ])
])
#let sheet(t) = block(width:324pt,breakable:false,[
  #grid(columns:(55pt,1fr,79pt),
    block(width:100%,fill:sun,inset:6pt,align(center,text(weight:"bold",size:13pt,"№ "+str(t.rank)))),
    block(width:100%,fill:ink,inset:6pt,align(center,text(fill:white,weight:"bold",size:13pt,"Battle Tower · Singles"))),
    block(width:100%,fill:leaf,inset:6pt,align(center,text(fill:white,weight:"bold",size:13pt,"Lv. 50"))))
  #block(width:100%,fill:mint,inset:(y:5pt),[
    #grid(columns:(1fr,1fr,1fr),..t.members.map(sprite))
  ])
  #block(width:100%,fill:ink,inset:6pt,text(fill:white,weight:"bold",size:11pt)[
    Mean streak  #t.mean wins #h(1fr) Silver  #t.silver / #data.n
  ])
  #v(6pt)
  #block(width:100%,height:43pt,text(size:11.2pt,t.note))
  #for m in t.members {
    line(length:100%,stroke:.55pt+sea)
    v(2pt)
    profile(m)
    v(2pt)
  }
  #line(length:100%,stroke:.85pt+leaf)
  #v(5pt)
  #text(size:9.7pt)[First sprite leads. Each ring adds 50 stat points before battle effects. Silver counts streaks reaching 35 wins. Rank by mean among #data.entries entries in the Emerald simulation (P80).]
])
#if mode == "charts" {
  for (i,r) in data.enumerate() {
    if i>0 {pagebreak()}
    let colors = (stats:(leaf,rgb("#89e1bc")),ivs:(rgb("#58449b"),rgb("#c7bdf6")),evs:(rgb("#a03c13"),rgb("#ffca71"))).at(r.key)
    wheel(r.values,limit:r.limit,accent:colors.first(),wash:colors.last())
  }
} else {
  for (i,pair) in data.teams.chunks(if phone {1} else {2}).enumerate() {
    if i>0 {pagebreak()}
    grid(columns:if phone {(324pt,)} else {(324pt,324pt)},column-gutter:54pt,..pair.map(sheet))
  }
}
