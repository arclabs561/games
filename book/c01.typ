#import "design.typ": *
#show: study
#set text(size:11.5pt)
#set par(leading:.50em,spacing:.85em)
#start(1,"Boggle","Can CUP and CAKE share?")

Shake sixteen letter dice into a square. Find words by walking between neighboring dice, including diagonally. You may use each die only once per word. Write down as many words as you can before time runs out.

Try this board made with the New Boggle dice. Find CUP, then CAKE. Now try to read them as one word, without lifting your finger.

#let roll = "DUPEACTSLAKETEAS"
#align(center)[#grid(columns:4, gutter:3pt, ..roll.clusters().map(ch => tile(ch, w:29pt, h:27pt)))]
#caption[Start on the C. Go up to U and right to P. From there it’s one diagonal step back to C.]

Every step works. Only the return to C is illegal. That spoils CUPCAKE on this board, but two of the sixteen dice have a C.

#ask[Could you spell CUPCAKE if you could turn and arrange every die by hand?]

#turn(title:"Four letters, three dice")
Only these three dice have any of C, P or K. The table shows which of those letters each die can supply.

#align(center)[#table(columns:4,align:center,
[Die],[C],[P],[K],rule,
[ACHOPS],[●],[●],[],
[CIMOTU],[●],[],[],
[AFFKPS],[],[●],[●])]

Both Cs are forced. They take ACHOPS and CIMOTU, leaving only AFFKPS for P and K. There’s one die too few. On *any* board with both CUP and CAKE, the words must share their C.

Remove any one of C, C, P and K, and the remaining three fit. Checking the letters individually would miss the shortage.

This is *Hall’s marriage theorem*. Each letter can have its own die exactly when every group of letters has enough dice between them. Count repeated letters separately. Once assigned, the dice can be laid in a snake across the board.

The edition matters. The classic dice have a different set of faces and can spell CUPCAKE. Try these in order.

#align(center)[AACIOT DKNOTU EHINPS \ ACDEMP ABILTY EGKLUY DENOSW]

#turn(title:"Why does TEA beat EAT?")
Here is a smaller board with only four playable squares. Shuffle T, E, E and A into them. As in Boggle, a move can be diagonal. Empty positions cannot be used.

#let fork(a,b,c,d)=grid(columns:3,gutter:3pt,tile(a),[],tile(b),[],tile(c,active:true),[],tile(d),[],[])
#align(center)[#grid(columns:2,column-gutter:35pt,row-gutter:8pt,align:center,
fork("T","A","E","E"),fork("E","E","A","T"),[One path for TEA],[Two paths for EAT])]

The outer squares cannot reach each other. Every three-letter word must put its middle letter in the center.

E lands there half the time. Then there is one TEA. A lands there a quarter of the time. Then either E can begin EAT, giving two paths. With T in the center, neither word works.

Both words average half a path per shuffle. Yet TEA appears on twice as many boards. A word can score only once, and words shared with opponents are crossed off. EAT’s two paths arrive together; they cannot earn two scores.

#turn(title:"Counting paths, counting boards")
Does that distinction survive on a full board? These are exact calculations for New Boggle, with fair dice and uniformly random placement. Percentages are rounded.

#align(center)[#table(columns:3,align:(left,right,right),
[Word],[Paths per roll],[Rolls with word],rule,
[TEA],[0.288],[17.67%],
[ATE],[0.288],[17.25%],
[EAT],[0.288],[16.71%])]

The identical averages have a reason. Fix a three-square path. Whenever it reads TEA, cycle its three dice to make EAT. The reverse cycle undoes the move. These two arrangements have equal probability. Add over all paths and the expected counts agree.

That argument counts a board once for every path on it. A player counts each word once. The two questions give different rankings.

Go back to the first board. TEA runs along the bottom. Its T and A are too far apart to make EAT or ATE with those same dice. Can you find a different A that gives you all three?

#caption[The #link("https://github.com/arclabs561/games/tree/main/boggle")[Boggle notebook] computes probabilities from the dice. The four-square example isolates the same counting distinction so we can see it without a program.]
