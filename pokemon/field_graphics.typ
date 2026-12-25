// Front matter, field diagrams and replay gauges share the guide's inks.
#let sea = rgb("#006757")
#let ink = rgb("#123845")
#let rose = rgb("#aa3c35")
#let gold = rgb("#ffcf53")
#let mint = rgb("#acf0ce")
#let foam = rgb("#f2faf3")
#let label(s, color: ink, paint: white) = block(width:100%,inset:(x:4pt,y:4pt),fill:color,align(center,text(size:10pt,weight:"bold",fill:paint,s)))
#let strip(chapter, topic) = grid(columns:(56pt,1fr),label(chapter,color:gold,paint:ink),label(topic))
#let card(body) = block(width:254pt,fill:foam, inset:0pt,[
  #set align(left)
  #set text(fill:ink,size:11pt)
  #set par(justify:false,leading:3.5pt)
  #body
])
#let matchup = card([
  #strip("TYPE", "Water × Ground")
  #grid(columns:(78pt,46pt,48pt,1fr),align:(left,center,center,center),inset:4pt,
    [*Attack*],[Water],[Ground],[*Together*],
    grid.cell(fill:gold)[*Electric*],[2],[0],text(fill:rose,weight:"bold","0 ×"),
    grid.cell(fill:rgb("#b0e5f3"))[*Ice*],[½],[2],[*1 ×*],
    grid.cell(fill:mint)[*Grass*],[2],[2],text(fill:sea,weight:"bold","4 ×"))
])
#let crossing(fairy,flying) = card([
  #strip("FIELD", "Damage from the type chart")
  #block(inset:7pt,[
    #grid(columns:(1fr,1fr),[– – –  Steel/Flying],text(fill:rose)[━  Steel/Fairy])
    #v(4pt)
    #block(width:240pt,height:102pt, {
      let y(n) = 83pt - (n - fairy)*144pt
      for n in (fairy,flying,fairy+.5) {
        place(top+left, dy:y(n) - 4pt,text(size:10pt,str(n)))
        place(top+left,dx:28pt,dy:y(n),line(length:192pt,stroke:.65pt+rgb("#a7bab7")))
      }
      for i in range(3) {
        place(top+left,dx:25pt+i*96pt,dy:90pt,text(size:10pt,("0","⅛","¼").at(i)))
      }
      place(top+left,dx:28pt,dy:y(flying),line(length:192pt,stroke:(dash:"dashed",thickness:1.7pt,paint:ink)))
      place(top+left,dx:28pt,dy:y(fairy),line(end:(192pt,-72pt),stroke:1.8pt+rose))
      for i in range(3) {
        place(top+left,dx:25.5pt+i*96pt,dy:y(fairy+i/4) - 2.5pt,circle(radius:2.5pt,fill:rose))
      }
      place(top+left,dx:120pt,dy:y(flying) - 4pt,circle(radius:4pt,fill:gold,stroke:1pt+ink))
    })
    #align(center)[Extra Ground hits per 18-type round]
  ])
])
#let gauge(hp,loss) = card([
  #strip("TURN 1", "Dragonite  /  HP remaining")
  #block(inset:8pt,[
    #for (name,n) in (("If the estimate held",hp - loss),("After Ice Punch",0)){
      block(width:100%,[#name #h(1fr) *#n / #hp*])
      v(3pt)
      block(width:100%,height:9pt,inset:1.5pt,fill:ink,block(width:100%,height:6pt,fill:rgb("#e1ebe5"),{
        if n>0 {block(height:6pt,width:n/hp*100%,fill:rgb("#39af7d"))}
      }))
      v(4pt)
    }
  ])
])
#let ring-match(names) = card([
  #strip("3 vs 3","Read from winner to loser")
  #for (i,party) in names.enumerate(){
    let letter = ("A","B","C")
    grid(columns:(30pt,1fr,45pt),align:horizon,inset:5pt,
      grid.cell(fill:mint,align:center,text(weight:"bold",letter.at(i))),
      text(size:10.3pt,party),
      grid.cell(fill:rgb("#ffecb1"),align:center,text(weight:"bold","→ "+letter.at(calc.rem(i+1,3)))))
  }
])

#let survival-counts(a,b,total) = card([
  #strip("SILVER", "How many attempts remain?")
  #block(inset:7pt,[
    #set text(size:10.5pt)
    #grid(columns:(66pt,1fr,1fr),gutter:6pt,align:left,
      [*Wins in a row*],[*Ursaring trio*],[*Dodrio trio*],
      ..((28,4),(34,5),(35,6)).map(((wins,k))=>{
        let bar(n,color)=block(width:100%,[
          *#n* #v(2pt)
          #block(width:100%,height:7pt,fill:rgb("#d8e5db"),block(width:n/total*100%,height:7pt,fill:color))
        ])
        ([#wins],bar(a.at(k),sea),bar(b.at(k),rose))
      }).flatten())
    #v(6pt)
    Each full track represents #total starting attempts. Silver is the 35th win.
  ])
])

#let attacking-stats(a,b) = card([
  #strip("ATTACK", "Two kinds of damage")
  #block(inset:7pt,[
    #set text(size:10.5pt)
    #grid(columns:(66pt,1fr,1fr),gutter:6pt,align:left,
      [*Stat*],[*Metagross*],[*Latios*],
      ..(("Attack",1),("Sp. Attack",3)).map(((label,k))=>{
        let bar(n,color)=block(width:100%,[
          *#n* #v(2pt)
          #block(width:100%,height:7pt,fill:rgb("#d8e5db"),block(width:n/250*100%,height:7pt,fill:color))
        ])
        ([#label],bar(a.at(k),sea),bar(b.at(k),rose))
      }).flatten())
    #v(6pt)
    Full track = 250 stat points at level 50, before items and battle effects.
  ])
])
