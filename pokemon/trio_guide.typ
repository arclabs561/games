#import "trio_radar.typ": wheel, route, defense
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
#let sprite(m) = {
  let png = bytes(data.pictures.at(m.species))
  let width = int.from-bytes(png.slice(16,20),endian:"big")
  let height = int.from-bytes(png.slice(20,24),endian:"big")
  assert(width > 0 and calc.rem(height,width) == 0)
  align(center,[
  #block(width:68pt,height:68pt,clip:true,
    place(top+left,image(png,format:"png",width:68pt,height:68pt*height/width,scaling:"pixelated")))
  #v(1pt)
  #text(weight:"bold",size:12.6pt,m.species)
  ])
}
#let violet = rgb("#352f60")
#let profile(m) = block(width:100%,inset:(y:6pt),[
  #set text(size:10.4pt)
  *#m.species* #h(1fr) #m.item · #m.nature · #m.ability
  #v(3pt)
  #m.moves.join(" / ")
  #v(3pt)
  #grid(columns:(1fr,)*6,..("HP","Atk","Def","SpA","SpD","Spe").enumerate().map(((i,s)) =>
    block(width:100%,fill:if calc.even(i) {rgb("#e3f2d3")} else {rgb("#f3f8ea")},inset:2pt,align(center,[#s *#m.stats.at(i)*]))))
])
#let panel(title, color, plot, note) = block(width:160pt,[
  #block(width:100%,fill:color,inset:4pt,align(center,text(weight:"bold",fill:white,title)))
  #scale(94%,reflow:true,plot)
  #block(width:100%,inset:3pt,text(size:10pt,note))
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
  #grid(columns:(160pt,160pt),gutter:4pt,
    panel("Road to Silver",leaf,route(t.entrants),[Of those starting each stretch, how many won it? Rings run from 20% to 100%.]),
    panel("Anabel’s attacks",violet,defense(data.attacks,data.attacks.map(a => t.answers.at(a).len())),[One ring per teammate who resists or is immune by type alone. Abilities excluded.]))
  #block(width:100%,fill:rgb("#eae6f6"),inset:4pt,align(center,[*Battle 35*  ·  #t.entrants.at(5) attempts reached Anabel. #t.silver beat her.]))
  #for m in t.members {
    line(length:100%,stroke:.55pt+sea)
    profile(m)
  }
  #line(length:100%,stroke:.85pt+leaf)
  #v(5pt)
  #text(size:9.7pt)[First sprite leads. Stats precede battle effects. Rank by mean wins in a row among #data.entries trios in the Emerald simulation (P80).]
])
#if mode == "charts" {
  for (i,r) in data.enumerate() {
    if i>0 {pagebreak()}
    if r.key == "route" {route(r.values)}
    else if r.key == "types" {defense(r.names,r.values)}
    else {
      let colors = (stats:(leaf,rgb("#89e1bc")),ivs:(rgb("#58449b"),rgb("#c7bdf6")),evs:(rgb("#a03c13"),rgb("#ffca71"))).at(r.key)
      wheel(r.values,limit:r.limit,accent:colors.first(),wash:colors.last())
    }
  }
} else {
  for (i,pair) in data.teams.chunks(if phone {1} else {2}).enumerate() {
    if i>0 {pagebreak()}
    grid(columns:if phone {(324pt,)} else {(324pt,324pt)},column-gutter:54pt,..pair.map(sheet))
  }
}
