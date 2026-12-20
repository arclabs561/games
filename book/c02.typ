#import "design.typ": *
#show: study
#start(2,"Drive Ya Nuts","A corner that won’t close")

Take seven hexagonal nuts, each numbered from 1 to 6 around its edges. Fit six around the seventh. Every touching pair of edges must agree. Turn the pieces any way you like, but keep them face up.

#align(center,image("assets/original.svg",width:215pt))
#caption[The puzzle in the box. Follow the six seams around the outside, then check the six that touch the middle.]

That’s the only solution, counting turns of the whole puzzle as one. I’d have been disappointed if there were a dozen. But I’d also have been disappointed if there were none.

Pick seven different pieces at random. Which disappointment is more likely? What if we start by taking apart a finished puzzle?

#turn(title:"Printing a new set")
Turn a nut until the 1 is at the top. We can put the other five numbers in any order. That gives $5 times 4 times 3 times 2 times 1 = 120$ different nuts.

Choose seven different ones. There are nearly 60 billion ways. Here’s how the count comes out.

#align(center)[#table(columns:2,align:(left,right),
[Solutions],[Sets],rule,
[None],[55,439,557,440],
[One],[3,180,020,160],
[Two or more],[867,991,320],rule,
[Total],[59,487,568,920])]
Choose uniformly among seven-piece sets and keep only solvable ones: 78.6% have one solution. Choose uniformly among solved arrangements instead: only 60.9% do. A set with ten solutions gets ten chances in that draw. Neither rule is known to describe the manufacturer.

#section("Where did the count come from?")
Start with a solution. Choose the center, then write a number on each seam between two outside nuts. Each outside nut now has three numbers spoken for. If they’re distinct, the three unused numbers can go on its free edges in six orders.

This lets us build rings that fit, discard those with duplicate pieces, then sort by which seven nuts we used. How often can the same seven turn up?

#turn(title:"Twenty solutions")
The record is twenty. Here’s a set that does it. Read each row counterclockwise around a nut, returning to 1 after the last number.

#align(center)[#table(columns:2,align:left,inset:(x:8pt,y:2.2pt),
[A],[1 2 3 4 5 6],
[B],[1 2 3 5 6 4],
[C],[1 2 3 6 4 5],
[D],[1 2 4 5 6 3],
[E],[1 2 5 6 4 3],
[F],[1 4 5 6 2 3],
[G],[1 6 4 5 2 3])]

Put A in the middle. Try to fill just the two spaces facing its 3 and its 4.

#align(center,image("assets/corner-crop.svg",width:151pt))
#caption[The question marks have to agree. Start with B above and C below. Which number does each put on the shared edge?]

Before you try all thirty ordered pairs, look for something the six rows have in common.

#turn(title:"Why A stays on the rim")
#align(center,image("assets/center-obstruction-crop.svg",width:188pt))
#caption[B puts 2 on the seam, C puts 5. The mismatch tells us where to look in the other rows.]

The number we want on the upper piece is the one just *before* 3. In rows B through G it’s always even. On the lower piece it’s the number *after* 4. It’s always odd. On B, remember to wrap around to 1.

In twenty solutions A never once sits in the middle.

#section("On the rim")
Even on the rim, A can’t have three nuts meet at that corner. Check its corner between 6 and 1. The number before 6 is always odd and the one after 1 always even.

Both ends of the edge facing the center have to work. Cross off 3 and 4, then 6 and 1. Which two edges can still face in?

#caption[Allow flips. B and a reversed D agree on 2. That disposes of our proof. Does it dispose of the conclusion?]
