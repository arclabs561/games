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
#set text(font:"New Computer Modern",size:12.6pt,fill:ink,lang:"en",hyphenate:false)
#set par(leading:4.6pt,spacing:0pt)
#set block(above:0pt,below:0pt)
#set page(..if mode == "charts" {
  (width:170pt,height:120pt,margin:0pt,fill:none)
} else if phone {
  (width:352pt,height:700pt,margin:14pt,fill:paper)
} else {
  (paper:"us-letter",flipped:true,margin:(x:45pt,y:32pt),fill:paper)
})
#let sprite(m, i) = {
  let png = bytes(data.pictures.at(m.species))
  let width = int.from-bytes(png.slice(16,20),endian:"big")
  let height = int.from-bytes(png.slice(20,24),endian:"big")
  assert(width > 0 and calc.rem(height,width) == 0)
  align(center,[
  #block(width:68pt,height:68pt,clip:true,
    place(top+left,image(png,format:"png",width:68pt,height:68pt*height/width,scaling:"pixelated")))
  #v(5pt)
  #text(weight:"bold",size:13pt,m.species)
  #v(5pt)
  #text(size:10.5pt,weight:"bold",if i == 0 {"LEAD"} else {"RESERVE " + str(i)})
  ])
}
#let violet = rgb("#352f60")
#let profile(m) = block(width:100%,inset:(y:8pt),[
  #set text(size:12.3pt)
  #grid(columns:(1fr,auto),align:(left,right),text(weight:"bold",size:13pt,m.species),text(fill:leaf,weight:"bold",m.item))
  #v(5pt)
  #text(fill:violet)[#m.nature nature · #m.ability ability]
  #v(5pt)
  #m.moves.join(" / ")
  #v(5pt)
  #grid(columns:(1fr,)*6,..("HP","Atk","Def","SpA","SpD","Spe").enumerate().map(((i,s)) =>
    block(width:100%,fill:if calc.even(i) {rgb("#e3f2d3")} else {rgb("#f3f8ea")},inset:2pt,align(center,[#s *#m.stats.at(i)*]))))
])
#let small-title(t) = text(weight:"bold",fill:leaf,size:13pt,t)
#let sheet(t) = block(width:324pt,breakable:false,[
  #set align(left)
  #grid(columns:(75pt,1fr,61pt),
    block(width:100%,fill:sun,inset:5pt,align(center,text(weight:"bold",size:12pt,"RANK "+str(t.rank)))),
    block(width:100%,fill:ink,inset:5pt,align(center,text(fill:white,weight:"bold",size:12pt,"Emerald · Tower singles"))),
    block(width:100%,fill:leaf,inset:5pt,align(center,text(fill:white,weight:"bold",size:12pt,"Lv. 50"))))
  #block(width:100%,fill:mint,inset:(y:4pt),[
    #grid(columns:(1fr,1fr,1fr),..t.members.enumerate().map(((i,m))=>sprite(m,i)))
  ])
  #v(7pt)
  #grid(columns:(1fr,1fr),gutter:12pt,
    [
      #block(text(size:22pt,weight:"bold",t.mean))
      #v(6pt)
      #block(text(size:12.2pt)[average wins in a row])
    ],
    [
      #block(text(size:22pt,weight:"bold",str(calc.round(100*t.silver/data.n,digits:1))+"%"))
      #v(6pt)
      #block(text(size:12.2pt)[earned the Silver Symbol])
    ])
  #v(5pt)
  #text(size:12pt)[We ranked #data.entries trios by average streak over #data.n starts each. The team heals between trainers. One loss ends the streak.]
  #v(7pt)
  #small-title("How many attempts lasted this far?")
  #v(5pt)
  #grid(columns:(1fr,auto),align:(left,right),text(size:11pt,"Wins in a row"),text(size:11pt,"Of "+str(data.n)+" starts"))
  #v(4pt)
  #grid(columns:(55pt,1fr,51pt),row-gutter:8pt,column-gutter:7pt,align:horizon,
    ..(14,28,35).map(k => {
      let n=t.rounds.at(int(k/7)-1)
      ([#k wins],block(width:100%,height:7pt,fill:rgb("#d8e5db"),block(width:100%*n/data.n,height:7pt,fill:leaf)),align(right,[*#n*]))
    }).flatten())
  #v(3pt)
  #text(size:11.3pt)[#t.entrants.at(5) reached Anabel at battle 35. #t.silver beat her for Silver.]
  #v(7pt)
  #small-title("Who resists Anabel’s attack types?")
  #v(3pt)
  #block(width:100%,fill:rgb("#eeeaf6"),inset:5pt,[
    #set text(size:12pt)
    #let groups = data.attacks.map(a => t.answers.at(a).join(", ")).dedup()
    #for names in groups {
      let types=data.attacks.filter(a => t.answers.at(a).join(", ") == names)
      grid(columns:(124pt,1fr),gutter:4pt,inset:(y:3pt),
        text(fill:violet,weight:"bold",types.join(" · ")),
        if names == "" {text(fill:rgb("#a03c13"),"No teammate")} else {names})
    }
    #v(2pt)
    #text(size:11pt)[Includes immunities. Counts only the Pokémon’s types. Abilities and items can change the damage.]
  ])
  #v(6pt)
  #small-title("The exact moves and stats tested")
  #v(2pt)
  #for m in t.members {
    line(length:100%,stroke:.55pt+sea)
    profile(m)
  }
  #line(length:100%,stroke:.85pt+leaf)
  #v(4pt)
  #text(size:11pt)[Level 50 stats before battle effects. Study P80 used one fixed computer player. #link(data.at("guide_url",default:"../trios.html")+"#team-"+str(t.index))[Full IVs, EVs and comparisons online.]]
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
    context {
      let bodies=pair.map(sheet)
      for body in bodies { assert(measure(body,width:324pt).height <= 672pt, message:"Entry exceeds page") }
      if phone {bodies.first()} else {align(center,grid(columns:(263pt,263pt),column-gutter:54pt,..bodies.map(b => scale(81%,reflow:true,b))))}
    }
  }
}
