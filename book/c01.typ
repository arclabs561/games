#import "design.typ": *
#import "assets/boggle-paths.typ" as routes
#show: study
#set text(size:11.5pt)
#set par(leading:.50em,spacing:.85em)
#v(18pt, weak: false)
#start(1,"Boggle","Can CUP and CAKE share?")

Shake sixteen letter dice into a square. Find as many words as you can before time runs out. Move to a neighboring die, even diagonally. Use each die only once per word.

Start on the dark C. Go up to U, then right to P. That’s one word, *CUP*.

#align(center, routes.board(routes.roll, 4, "CUP", (routes.cup,), side: 33pt))

Lift your finger and find *CAKE*. You can start on the same C because it’s a new word.

#ask[Now try *CUPCAKE* in one go. From the P you can step diagonally back to C. Why can’t you take that step?]

Two of the New Boggle dice have a C. Suppose I let you turn and arrange every die by hand. Could you spell CUPCAKE then?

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

The classic dice have different faces. Trace *CUPCAKE* on seven of them. At the second C, turn down and read back to the left.

#align(center, routes.classic())

#turn(title:"Why does TEA beat EAT?")
Here is a smaller board with only four playable squares. Shuffle T, E, E and A into them. As in Boggle, a move can be diagonal. Empty positions cannot be used.

#align(center, routes.forks)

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

Here’s the bottom left of our first board. Follow TEA. Its T and A are too far apart to spell EAT or ATE on those same dice.

#align(center, routes.board(routes.roll.slice(8,11) + routes.roll.slice(12,15),
  3, "TEA", ((3, 4, 5),), side: 23pt))

Keep T and E. Can you find another A that gives you all three words?

#caption[#link("https://github.com/arclabs561/games/tree/main/boggle")[Boggle notebook and exact counts]]
