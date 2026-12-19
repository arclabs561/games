#import "design.typ": *
#set page(width:540pt, height:789pt, margin:(x:70pt,y:104pt))
#set document(date:none)
#set text(font:"New Computer Modern",lang:"en",size:16pt,fill:ink,hyphenate:false)
#set par(leading:.58em,spacing:1em)
#show link: set text(fill:sea)
#let question(title)=block(below:24pt,text(size:23pt,weight:"bold",title))
#let cards(ns)=align(center,grid(columns:ns.len(),gutter:8pt,..ns.map(n=>rect(width:40pt,height:51pt,stroke:.8pt+gray,radius:2.5pt,align(center+horizon,text(size:19pt,str(n)))))))

#question("Which pair would you take?")
Start with four tens in the center. You’ve erased 3 and 7. Five cards remain in your hand.

#cards((1,2,4,8,9))

Take 1 and 9, or take 2 and 8. Both choices erase two cards. Could one of them cost you the rest of the hand?

Clear the rest in groups that make ten. You may add, subtract and multiply. Each group can use at most one center card.

#v(8pt)
#link("https://games.invalid/erase-answer")[See the two endings in Erase]
#v(18pt)
#block(below:6pt)[#emph[Another place to try the idea]]
In FreeCell you can send a red three home for good. But where will you put the black two?

#link("https://games.invalid/c04")[Try the move in FreeCell]

#pagebreak()
#question("Would you keep the six?")
In Tenzi you raced to make all ten dice match. Try the same instinct with five dice in Yahtzee. You have one roll left.

#cards((1,1,1,1,6))

You’ll score the sum of all five dice. Five of a kind also earns a 100-point bonus on this scorecard.

Would you keep four ones and chase the bonus, or keep the six and roll four dice again?

#v(8pt)
#link("https://games.invalid/c15")[Try to beat 252, then 253]
#v(18pt)
#block(below:6pt)[#emph[Back to the race]]
Looking for a bigger group can shorten the average game. How can it also make you lose more often?

#link("https://games.invalid/c14")[Go back to Tenzi]

// A short invitation on the spare half of an odd final spread.
#for (i, row) in games.enumerate() {
  let j = games.position(g => g.slug == row.related)
  pagebreak()
  text(13pt, style: "italic")[From #row.name to #games.at(j).name]
  v(15pt)
  question(row.bridge.title)
  row.bridge.body
  v(16pt)
  link("https://games.invalid/c"+(if j < 9 {"0"} else {""})+str(j+1))[Try the #games.at(j).name chapter]
  v(8pt)
  link("https://games.invalid/p"+str(j+1))[Read the full argument]
  v(1fr)
  line(length:100%,stroke:.5pt+hair)
  v(6pt)
  text(13.5pt)[#emph[Back to #row.name]\
    #row.condition #row.claim]
  v(7pt)
  link("https://games.invalid/n"+str(calc.floor(i/3)))[#text(size:13.5pt)[How to check this result]]
}
