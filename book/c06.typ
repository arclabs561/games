#import "design.typ": *
#show: study
#set text(size:11pt)
#set par(leading:.44em,spacing:.75em)
#start(6,"Cannonballs","Two piles of a hundred")
You have a hundred counters and want to arrange them as a pile, then spread them into a square without losing any. A flat square is easy, ten rows of ten. Can the same hundred make a pile with a rectangular base?

Build each layer one row shorter and one column narrower than the layer below. A base of four rows and eleven columns gives four layers. Stop when the short side reaches one.

#align(center)[#table(columns:2, [Layer], [Counters], [Bottom], [$4 times 11 = 44$], [Next], [$3 times 10 = 30$], [Next], [$2 times 9 = 18$], [Top ridge], [$1 times 8 = 8$])]

These add to a hundred. A base of five by eight also works. Its layers hold 40, 28, 18, 10 and 4 counters.

But the two bases have different gaps between their side lengths, seven and three. Here’s a new puzzle. Lift the limit of a hundred counters. Instead, insist on the *same gap* for both heights.

#ask[Can a four-layer pile and a five-layer pile both flatten into squares when their bases have the same gap? The two squares need not be the same size. Try gaps of zero, one and two before reading on.]
#turn(title:"Add the two piles")
Call the gap $d$. A layer with short side $k$ contains a square of $k^2$ counters and $d$ extra columns of $k$ counters each.

#align(center)[#grid(columns:5,gutter:3pt,..range(15).map(i => if calc.rem(i,5) < 3 {circle(radius:4pt,fill:sea)} else {square(size:8pt,fill:rust)}))]
#caption[One layer with short side three and gap two. Nine round counters make the square. Six square counters fill the extra columns.]

For four layers the squares contribute $1+4+9+16=30$. Each extra column contributes $1+2+3+4=10$. For five layers the corresponding counts are 55 and 15. Thus the totals are
$ A=30+10d, quad B=55+15d. $
Both are divisible by five. If a square is divisible by five, its side is divisible by five too, so the square is divisible by 25. If both piles were squares, their sum would therefore be divisible by 25.

Yet $A+B=85+25d$, always ten more than a multiple of 25. *No gap can work for both heights.*

What about five and seven layers? Seven layers give $140+28d$. Try a gap of 23.
$ 55+15 times 23 = 20^2, quad 140+28 times 23 = 28^2. $
The next common gap is 183,703. The paper finds every one by running a rule backwards.
