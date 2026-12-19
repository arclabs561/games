#import "design.typ": *
#show: study
#set text(size:11.2pt)
#set par(leading:.43em,spacing:.7em)
#let open(g,h) = {
  align(center)[#text(size:16pt,weight:"bold",h)\
  #text(size:10.5pt,style:"italic",g)]
  v(5pt)
}
#let note(g,t,url,s) = block(above:13pt,below:13pt)[
  #let pos = games.position(row => row.name == g)
  #assert.ne(pos, none, message: "Unknown study in further reading: " + g)
  #let i = pos + 1
  #link("https://games.invalid/c" + (if i < 10 { "0" } else { "" }) + str(i))[#text(weight:"bold",fill:ink,g)]\
  #link(url)[#text(size:11.5pt,style:"italic",t)]\
  #v(3pt)
  #s
]
#open("Other voices  /  1","When can we stop trying?")
#note("Boggle","Dan Vanderkam","https://www.danvk.org/2025/04/23/boggle-solved.html")[
  How long should we keep trying to improve a board? Vanderkam kept finding the same good boards. He got his proof by bounding whole families of boards at once. His 3,625 points use the ENABLE2K list. The Boggle study uses ENABLE1.
]
#note("Drive Ya Nuts","Eric Mortensen","https://www.geekyhobbies.com/drive-ya-nuts-puzzle-review-and-solution/")[
  Mortensen starts in the middle, works clockwise and backs up when he gets stuck. I like his honesty about what he still doesn’t know after solving it. Could there be another answer? Our twenty-solution set uses different pieces.
]
#note("Spot It","Collin Park","https://collinpark.blogspot.com/2013/06/but-wait-spot-it-has-only-55-cards.html")[
  Park counts the snowman just six times in a deck of 55. Both missing cards need it. Then he changes the record of a card to test his checker. I’d like to try the reverse. If you tell me which pairs broke, can I fix the record?
]
#pagebreak()
#open("Other voices  /  2","The move we’d rule out")
#note("FreeCell","Gary Gagliardi","https://practicalstrategy.substack.com/p/strategy-from-solitaire-3-freecell")[
  It’s tempting to put a king in a free cell to uncover an ace. Gagliardi asks how we’ll get the king out. It needs an empty column. In our deal the obstruction is smaller still. A black two needs somewhere to go for one move.
]
#note("Mastermind","Dave Computes","https://davecomputes.blogspot.com/2016/08/dave-computes-mastermind-strategy.html")[
  Dave tries 1134 even after the reply to 1122 rules it out. A guess can earn its keep by separating the codes still in play. In our six-secret position, try the impossible guess 1161. Each possible reply identifies a different secret.
]
#note("Cannonballs","Mathematical Meanderings","https://voodooguru23.blogspot.com/2022/01/pyramidal-numbers.html")[
  A 24-layer square pile spreads into a square 70 balls across. That’s the old puzzle. Now try a rectangular base and ask for two heights that work with the same extra width. Suddenly we can rule out a whole family with a handful of leftovers.
]
#pagebreak()
#open("Other voices  /  3","Who can see what?")
#note("Hanabi","Evan Chen","https://blog.evanchen.cc/hanabi/")[
  Suppose we discard a green three and the spare is on the very bottom. We may have thrown away the perfect score. Chen describes when he’d rather give a clue his partner is sure to follow than squeeze more information into it.
]
#note("Codenames","James Somers","https://jsomers.net/glove-codenames/")[
  Would GRENADE get you to ROUND, FIGHTER and PALM? Somers’s program missed a clue a person found. He noticed that two strong connections could drown out a third. Which word is weakest?
]
#note("Yu-Gi-Oh!","Johnny Li","https://www.tcgplayer.com/content/article/Starters-and-Extenders-How-to-Build-Winning-Yu-Gi-Oh-Decks/25e1ccfc-23ad-40a4-a414-dbdd90020406/")[
  Li tried 30 hands. Pot of Desires started the play in four and extended it in 26. Same card, different job. If we always count it as a starter, which of those hands are we pretending we can play?
]
#pagebreak()
#open("Other voices  /  4","When should we believe it?")
#note("Egyptian Ratscrew","Katie Steckles","https://www.newsroom.hlf-foundation.org/blog/article/let-the-games-begin/")[
  Steckles remembers being good at Beggar-my-neighbour. Then comes the snag. Once the cards are dealt, nobody makes a decision. Her loop has no slaps. Our question is whether a game can keep going even when either player can win the pile.
]
#note("Chess ratings","justaz on Lichess","https://lichess.org/@/justaz/blog/exact-ratings-for-everyone-on-lichess/klIoAEAU")[
  Imagine rating a whole month’s games in one go. The last game can then tell us about the first. That’s useful in hindsight. How well would those ratings have predicted a month we hadn’t seen yet?
]
#note("Peggle","Ryan’s Game Ryviews","http://www.ryviews.org/2014/06/peggle-tips-and-tricks-general-strategy.html")[
  Ryan suggests grabbing the green peg before your friend can. Now I want to know who shoots first. #link("http://doingbayesiandataanalysis.blogspot.com/2013/11/optional-stopping-in-data-collection-p.html")[John Kruschke] asks a different question. What changes if we get to choose when to stop looking? His tests and our 95% rule use different cutoffs.
]
#pagebreak()
#open("Other voices  /  5","What are we playing for?")
#note("Erase","Jen Moffett","https://moffett4understandingmath.com/2018/05/16/game-making-ten/")[
  In Moffett’s classroom, children say the pair aloud and take both cards off the table. Now keep one of those two cards in play. That little change gives us the choice between two nines in Erase. How much does that change the game?
]
#note("Tenzi","David Ding","https://www.davidyding.com/navPages/riddlers/fiddler10042024")[
  Ding counts opening rolls. Four matching dice look promising until five of the remaining six agree. He has to subtract those rolls to count games that start with a largest group of four. Turn that subtraction around and it tells us when to switch.
]
#note("Yahtzee","Patrick Liscio","https://ballparkfigures.substack.com/p/yahtzee")[
  An extra Yahtzee can be worth chasing even with a straight still to fill. Liscio asks how playing for points differs from playing to win. Try our four ones twice, first against one opponent, then against nine. We don’t change a single die.
]
#pagebreak()
#open("Other voices  /  6","Which distance counts?")
#note("Escape Velocity Nova","Decoy Badger","https://lparchive.org/Escape-Velocity-Nova/Update%2026/")[
  The pilot has tried the triangle and the New Ireland run. Why go back to Earth and Europa? No hyperspace delay means fewer wages spent on escorts. A ship’s ledger gives us a different clock. See also #link("https://mackys.livejournal.com/768899.html")[mackys’s first million].
]
#note("Pokémon","Tim Schmitz","https://quantimschmitzcom.wordpress.com/2023/08/12/the-best-pokemon-type-combinations-according-to-game-theory/")[
  Schmitz’s ranking puts Water/Flying on top even with its fourfold Electric weakness. He limits attacks to the user’s own types. What happens if a Pokémon can learn a move outside that list? Even the meaning of “best” depends on who gets to choose the attacks.
]
#note("Maps","Alan Zucconi","https://www.alanzucconi.com/2015/09/30/colour-sorting/")[
  Zucconi reverses the light-to-dark direction in alternate bands of hue. One band ends dark and the next starts dark. You can almost see the join disappear. This is the trick to try before asking a solver for the shortest shelf.
]
