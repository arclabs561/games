#import "design.typ": *
#show: study
#align(center)[#text(size:26pt,weight:"bold")[Games]]

When I wrote a program to solve Drive Ya Nuts, I drew seven hexagons in a #link("https://github.com/arclabs561/games/blob/main/drive_ya_nuts/solver.py")[comment]. I started at the center and worked around the rim.

#let hex(x,y,n) = place(top+left, dx:x, dy:y)[
  #polygon(fill:if n==1 {tint} else {white}, stroke:.8pt+ink,
    (0pt,21pt),(12pt,0pt),(36pt,0pt),(48pt,21pt),(36pt,42pt),(12pt,42pt))
  #place(top+left, dx:20pt, dy:13pt, text(size:13pt, weight:"bold",str(n)))
]
#align(center)[#block(width:120pt,height:126pt)[
  #hex(36pt,42pt,1) #hex(36pt,84pt,2) #hex(72pt,63pt,3)
  #hex(72pt,21pt,4) #hex(36pt,0pt,5) #hex(0pt,21pt,6) #hex(0pt,63pt,7)
]]

The numbers here show the order. On the pieces themselves, the numbers 1 to 6 go around the edges. Touching edges have to match. Once I picked a piece for the second spot, there was only one way to turn it.

Farther down in that comment I’d given myself a longer job. Suppose we could print our own pieces. How often would seven different ones even make a puzzle?

Pick a finished arrangement of seven distinct pieces uniformly at random. Take it apart. What’s the chance the pieces fit together another way?

#caption[In the contents, tap a game for the short chapter or its paper for the full argument.]

#turn(title:"Chapters and papers")
#set par(leading:.42em,spacing:.6em)
#let base = "https://games.invalid/"
#grid(columns:(16pt,1fr,30pt),row-gutter:13pt,..games.enumerate().map(((j,row))=>(
  text(fill:gray,size:10.5pt,str(j+1)),
  link(base+"c"+(if j < 9 {"0"} else {""})+str(j+1))[#text(weight:"semibold",size:11pt,row.name) #h(2pt) #text(fill:ink,size:10.6pt,row.topic)],
  align(right,link(base+"p"+str(j+1))[#text(size:10.5pt)[Paper]])
)).flatten())
#v(12pt)
#link(base+"voices")[Further reading] #h(1fr) #link(base+"papers")[How to check a result]
