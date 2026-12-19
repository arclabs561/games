#import "design.typ": *
#show: study
#set text(size:11.5pt)
#set par(leading:.48em,spacing:.8em)
#let base = "https://games.invalid/"
#let repo = "https://github.com/arclabs561/games/blob/main/"
#for (i,row) in games.enumerate() {
  if calc.rem(i,3)==0 {
    if i > 0 {pagebreak()}
    align(center)[#text(size:16pt,weight:"bold")[How to check a result] #h(5pt)
      #text(size:11pt,fill:gray)[#(calc.floor(i/3)+1) / 6]]
  } else { v(1fr) }
  let j = games.position(other => other.slug==row.related)
  let test = sys.inputs.at(row.slug)
  block(above:12pt)[
    #text(size:14pt,weight:"bold",row.name) #h(1fr) #link(base+"p"+str(i+1))[Read paper]
    #v(3pt)
    #row.condition #row.claim
    #v(3pt)
    #row.method
    #v(3pt)
    #text(size:10.5pt)[#link(repo+test)[Check the calculation] #h(1fr) #link(base+"p"+str(j+1))[See also #games.at(j).name]]
  ]
}
