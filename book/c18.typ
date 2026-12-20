#import "design.typ": *
#show: study
#set text(size:11.5pt)
#set par(leading:.5em,spacing:.85em)
#let swatch(c,w:60pt,h:44pt)=rect(width:w,height:h,fill:rgb(c),stroke:none)
#let rows=json("assets/shelves.json")
#let short=rows.at(1)
#let learned=rows.at(2)
#let fixed=json("assets/constrained.json")
#let votes=json("/maps/results/neighbors.json")
#let views=json("/maps/results/views.json")
#let palette=views.palette
#let chip(name)=palette.at(views.names.position(x=>x==name))
#let strip(cs,h:32pt)=grid(columns:(1fr,)*cs.len(),gutter:0pt,..cs.map(c=>swatch(c,w:100%,h:h)))
#let shelf(row)=strip(row.palette,h:25pt)
#let winners=votes.orders.at("most nearest neighbors")
#assert.eq(short.names.at(134),"midnightblue")
#assert.eq(short.names.slice(0,2),("black","maroon"))
#assert.eq(votes.nearest.black,"midnightblue")
#assert.eq(views.learning.last().palette,learned.palette)

#let figcap(body) = { counter("chapter-figures").step(); caption(context [Fig. #counter("chapter-figures").display(). #body]) }
#let tabcap(body) = { counter("chapter-tables").step(); caption(context [Table #counter("chapter-tables").display(). #body]) }
#let books=("powderblue","slateblue","slategray","sienna")
#start(18,"Maps","Sorting a bookcase")

Suppose you want to sort your books by color. Keep powder blue and sienna at the ends. Which middle book goes first?

#strip(books.map(chip),h:32pt)
#figcap[Powder blue, slate blue, slate gray, sienna.]
#strip(("powderblue","slategray","slateblue","sienna").map(chip),h:32pt)
#figcap[Swap the middle books. The blues no longer touch.]

Add the three changes, or minimize the largest?

#tabcap[Oklab distances between successive covers.]
#table(columns:(1fr,auto,auto),inset:3pt,
  [Order],[Sum],[Largest],rule,
  [Blues together],[0.6865],[0.3724],
  [Middle swapped],[0.6894],[0.2847])

The swap raises the sum by less than half a percent but cuts the largest step by nearly a quarter.

*Why four?* With three books, leaving out the longest pair minimizes both scores. Four is the first size where they can disagree.

#caption[We measure straight-line distance in Björn Ottosson’s #link("https://bottosson.github.io/posts/oklab/")[Oklab]: lightness and two color directions. Each cover keeps the same recorded color wherever we put it.]

#turn(title:"Which gray is brighter?")
Which of the two little squares looks lighter?

#grid(columns:(1fr,1fr),gutter:0pt,
rect(width:100%,height:92pt,fill:rgb("#171717"),stroke:none,align(center+horizon,swatch("#888888",w:42pt,h:42pt))),
rect(width:100%,height:92pt,fill:rgb("#f1f1f1"),stroke:none,align(center+horizon,swatch("#888888",w:42pt,h:42pt))))
#figcap[Both small squares are the same gray, \#888888.]

The dark surround can make its square look brighter. This is simultaneous brightness contrast. The same gray spine may look different between two navy books and between two white ones.

#grid(columns:(1fr,1fr),gutter:0pt,
  ..("#171717","#f1f1f1").map(bg=>rect(width:100%,height:58pt,inset:0pt,fill:rgb(bg),stroke:none,
    align(center+horizon,swatch("#888888",w:100%,h:20pt)))))
#figcap[The same two squares stretched out until they touch.]

There’s no seam in the gray strip. When we give each pair of covers a single distance, we’re already ignoring the books on either side.

#caption[#link("https://doi.org/10.1016/j.visres.2020.04.012")[Sinha and colleagues (2020)] study brightness perception. These patches illustrate the effect. We have not tested readers’ preferences for our shelves.]

#turn(title:"Which gray goes in the middle?")
A black book, a white book and room for one more. Which of these two grays would you put between them to make the two steps look about equal?

#let trio(middle)=rect(width:100%,height:46pt,inset:1pt,stroke:.55pt+gray)[#strip(("#000000",middle,"#ffffff"),h:44pt)]
#trio("#bcbcbc")
#figcap[The lighter gray. A light meter puts it halfway.]
#trio("#636363")
#figcap[The darker gray. Oklab puts it halfway.]

Imagine a light meter that reads 0 for black and 100 for white. The top row reads 0, 50, 100. But the jump from black to gray may look much bigger than the jump from gray to white.

Oklab tries to account for that. On its lightness scale the pale gray is already 79% of the way to white. The darker gray is halfway.

For grays, we can go back from Oklab to the meter by cubing the fraction. Halfway gives
$ 1/2 times 1/2 times 1/2 = 1/8. $
So the meter reads just *12.5* for the darker gray.

#caption[Approximate values for an ideal sRGB screen. The two grays are \#BCBCBC and \#636363. Your choice may differ from either rule.]

#turn(title:"Where is midnight blue?")
Here are 139 books, one per distinct named web color, in the order we found with the least total change. Below are the two ends, enlarged.

#shelf(short)
#figcap[All 139 covers in the least-total-change order.]
#v(5pt)
#strip(short.palette.slice(0,5),h:26pt)
#figcap[1–5. Black, maroon, dark red, firebrick, brown.]
#strip(short.palette.slice(133),h:26pt)
#figcap[134–139. Indigo, midnight blue, navy, dark blue, medium blue, blue.]

Black is first. Its closest match is midnight blue, book 135. What if we slip it between black and maroon? Only three steps change.

#table(columns:(1fr,auto,1fr,auto),inset:(x:2pt,y:4pt),
  [Before],[],[After],[],rule,
  [Black–maroon],[0.407],[Black–midnight],[0.322],
  [Indigo–midnight],[0.101],[Midnight–maroon],[0.269],
  [Midnight–navy],[0.054],[Indigo–navy],[0.137],
  [*Total*],[*0.562*],[*Total*],[*0.727*])
#tabcap[Moving midnight blue changes three steps. Totals use unrounded distances.]

The first step gets shorter, but the sum goes up by 0.165. Could we make the largest step smaller at less cost?

#turn(title:"A shelf learned from the covers")
Black must touch something. Even at the end of a shelf, it forces a jump of at least 0.322. Can we keep every other jump that small?

To encourage nearby spots to hold similar covers, let them adjust together. Give each spot on a line a color. Pick a cover at random. Find the spot whose color matches it best. Pull that spot’s color toward the cover, and pull nearby spots along a little too. Gradually narrow the neighborhood.

#for frame in views.learning [
  #shelf(frame)
  #figcap[#if frame.step==0 [Start, mostly dark to light.] else if frame.step==2000 [After 2,000 updates.] else [After 27,800 updates.]]
]

This is #link("https://doi.org/10.1007/BF00337288")[Teuvo Kohonen’s] self-organizing map (SOM). Each row shows the same 139 covers sorted by the spots they match best at that stage.

The last shelf starts with black and midnight blue. No other jump exceeds theirs. The map never got a score for keeping that jump small.

The sum rose from 8.133 to 8.975. That’s more than the cost of moving one book. Must we pay so much to get the smallest possible worst jump?

#caption[This run used seed 0. Across seeds 0 through 19, the map reached the bound 18 times.]

#turn(title:"How much does smoothness cost?")
Forbid just one neighboring pair, black and maroon. Minimize the sum again.

#text(size:10.5pt)[Shortest shelf without that pair]
#shelf(fixed)
#figcap[Total 8.13896. Worst jump 0.32193.]
#strip(fixed.palette.slice(0,5))
#figcap[1–5. Black, midnight blue, navy, dark blue, medium blue.]

Compared with the original shelf, the total increases by only 0.069%. The worst jump falls by about 21%, all the way to the lower bound.

Moving midnight blue alone cost 0.165. Rearranging the shelf costs only 0.0056. Could we spend still less if we allowed a jump of 0.40?

You still can’t put maroon next to black. We’ve already found the shortest shelf without that pair. It also has the smallest possible worst jump. Loosening the limit buys us nothing until we let that one pair back in.

#caption[The solver, HiGHS, reported zero gap for both minimum totals using floating-point distances. With another formula, CIEDE2000, black’s closest match changes to dark slate gray. The shortest shelf then also has the smallest worst jump.]

We got black its closest match. Did we do as well for the other 138 books?

#turn(title:"Four books want slate gray")
Give each book a point if its closest color in the collection is immediately to its left or right.

#tabcap[Books beside their closest match.]
#table(columns:(1fr,auto),[Shelf],[Points out of 139],rule,
 [Least total color change],[#votes.orders.shortest.score],
 [Black and maroon kept apart],[#votes.orders.constrained.score],
 [Self-organizing map],[#votes.orders.at("1D SOM").score])

Fixing black’s problem actually cost us a point overall. Could we start over and get all 139?

#strip(("dimgray","gray","lightslategray","steelblue").map(chip))
#figcap[Dim gray, gray, light slate gray and steel blue. Each has the same closest match.]
#align(center)[#swatch(chip("slategray"),w:66pt,h:32pt)]
#figcap[Slate gray, the closest match for all four.]

#ask[Place those five books. How many of the four requests can you grant? Does slate gray get a point of its own? It wants light slate gray.]

#turn(title:"The five requests we must refuse")
Slate gray has two sides. Put light slate gray on one side and steel blue on the other. Three books score, including slate gray. Two miss out.

#strip(("lightslategray","slategray","steelblue").map(chip))
#figcap[Light slate gray and slate gray choose each other.]

Three more books each need three different neighbors to satisfy every request involving them.

#tabcap[Three more books with too many requested neighbors.]
#table(columns:(.94fr,1.6fr),[Book],[Required neighbors],rule,
 [Midnight blue],[Black, indigo, navy],
 [Orange],[Dark orange, goldenrod, sandy brown],
 [Medium turquoise],[Dark turquoise, medium aquamarine, turquoise])

Each row costs at least one point. No requested pair appears in two rows or in the slate gray group, so we can add the losses. At most $139-2-3=134$ books can score.

#shelf(winners)
#figcap[This #link("https://github.com/arclabs561/games/blob/main/maps/results/neighbors.json")[order] scores #votes.optimum. Only black, dark orange, dim gray, gray and medium aquamarine miss their matches. Notice how patchy the shelf looks.]

#turn(title:"What counts as a group?")
Instead of insisting that every book touch its closest match, put them in the same section of the bookcase. How many sections can we have?

#strip(("black","midnightblue","navy","darkblue","indigo").map(chip))
#figcap[Black, midnight blue, navy, dark blue and indigo.]

Start with black and follow each book’s choice.

#align(center)[Black $arrow.r$ midnight blue $arrow.r$ navy $arrow.l.r$ dark blue]
#figcap[Each arrow points to the closest color.]

Indigo also chooses midnight blue. That puts all five books in the same section, even though midnight blue can’t sit beside all three of its partners.

Every chain ends at a pair that choose each other. To see why, follow the arrows. Each step must be shorter than the last unless it takes you straight back. A finite shelf can’t keep supplying shorter steps.

Books linked by an arrow reach the same final pair. So we can give each such pair a section of its own. Counting the pairs gives *#votes.groups.len() sections*. None can be split without breaking a link.

#turn(title:"Can we use one distance cutoff?")
The last rule puts black and midnight blue together even though they are quite far apart. Instead, pick a distance. Put two books in the same section whenever they’re within that distance. Keep following the links, as before.

#shelf(fixed)
#figcap[The shelf with black and maroon kept apart. Every step is at most the distance from black to midnight blue.]

#strip(fixed.palette.slice(0,3))
#figcap[Black · midnight blue · navy]

Can we give black a companion and still get two or more sections?

A cutoff below the first step leaves black alone. Once we allow that step, we allow *every* step on this shelf. Walk along it and all 139 books end up in one section.

These are two ways to *cluster* the same colors. With a nearest match for each book, 42 groups are possible. With a single cutoff, we can’t even get two without leaving black on its own.

#turn(title:"The colors on a grid")
To draw regions we need a color chart. Use the same rule on 400 adjustable squares, this time with 1,000 random colors.

#let frames=json("assets/mapframes.json")
#let grid-at(n,size)=grid(columns:(size,)*20,gutter:0pt,..frames.at(str(n)).hex.map(c=>swatch(c,w:size,h:size)))
#align(center)[#grid(columns:(96pt,96pt),gutter:12pt,
  grid-at(0,4.8pt),grid-at(100,4.8pt),[Start],[100 updates])]
#figcap[The same grid at 0 and 100 updates. A wide neighborhood pulls many samples toward similar colors.]
#align(center)[#grid-at(20000,6pt)]
#figcap[After 20,000 updates. As the neighborhood shrinks, nearby squares can take on different colors again.]

Where would you draw the boundary between blue and purple? The map gives us a smooth transition. Choosing a boundary still takes a rule.

#caption[Distances here use sRGB, the red, green and blue coordinates of a screen color.]

#turn(title:"Which grid matches a new color?")
One might expect the final grid to give the closest match to a new color. The starting jumble actually did a little better.

#table(columns:(1.55fr,1fr,1fr,1fr),[Updates],[0],[100],[20,000],rule,
  [Mean distance to best match],[0.084],[0.341],[0.092],
  [Two best share an edge],[9],[983],[879])
#tabcap[Counts out of 1,000 fresh colors. Seeds 0, 1 and 2 supplied the training colors, initial grid and test colors.]

The washed-out middle grid scores 983 out of 1,000 for neighbors. Its two best matches are usually beside each other, even when both are poor matches.

Shuffle the final grid. Every match stays just as close in color. How often will the two best squares still share an edge?

A 20 by 20 grid has $20 times 19$ horizontal joins and as many vertical ones. Among the 79,800 possible pairs of squares, only 760 share an edge. After a uniform shuffle the chance is *one in 105*.

#import "/maps/bookcase.typ": groups, cuts, regions, case
#turn(title:"Six shelves, 24 spaces each")
Our 139 books fit in a bookcase with five spaces to spare. Could we give each shelf a different part of the color map?

We trained a new ten-by-ten map on the actual covers, using Oklab again. Each book goes to the square whose color matches it best.

#align(center)[#regions(size:20pt)]
#figcap[Numbers count books. Letters A–F label the six regions in otherwise empty squares. Each cell shows the cover color closest to its learned color.]

The upper right square is painted midnight blue, but only black files there. Midnight blue itself finds a closer match one square below, with navy and dark blue.

#turn(title:"The pale books won’t fit")
We drew the boundaries by joining neighboring squares into larger and larger patches. At each step we joined the two touching patches that added the least variation within them. We stopped at six.

#align(center)[#case(groups.som.members)]
#figcap[One row per patch, ordered by lightness within a row. The vertical line marks the end of a shelf. Each stripe is one book.]

The pale patch at bottom left has 39 books. Fifteen spill over. The last shelf has eight too many. The empty space elsewhere would take them all, but we’d have to break up the groups.

The self-organizing map put similar colors near each other. *We* chose how to draw the boundaries. What if we grouped the books directly?

#turn(title:"Grouping the books directly")
*K-means.* Give each shelf a sample color. Send every book to its closest sample. Replace each sample by the average color of its books and repeat until no book moves.

*Complete linkage.* Start with every book alone. Merge the two groups whose most distant cross-group pair is closest. Stop when six groups remain.

#table(columns:(1.35fr,auto,auto,auto),inset:(x:3pt,y:5pt),
 [Method],[Largest],[Excess],[Kept],rule,
 [Map patches],[39],[23],[126],
 [K-means],[42],[22],[130],
 [Complete linkage],[51],[36],[133])
#tabcap[Excess counts books beyond the 24 places on each shelf. Kept counts books grouped with their closest match, before moving any overflow.]

Complete linkage gives one group 51 books and leaves black in a group by itself. K-means puts light blue with pink. The map separates them.

We asked for six groups. We never told any of the methods when a shelf was full.

#turn(title:"Where do the five spaces go?")
Keep the books in the order with the smallest total color change. We can still choose where one shelf ends and the next begins.

With five empty spaces to distribute among six shelves there are 252 ways to make the cuts. In the best one, 132 books share a shelf with their closest match.

#align(center)[#case(cuts.fixed_orders.shortest.maximum.sections,slots:24,size:8.8pt,height:12pt)]
#figcap[Keeping the order. The five gaps come at the right ends.]

If we can start over, take the 42 groups formed by following the arrows. Pack each group intact.

#align(center)[#case(cuts.reordered.sections,slots:24,size:8.8pt,height:12pt,marked:true)]
#figcap[Black lines separate groups. Five shelves of 23 and one of 24 keep all 139 matches together.]

The second arrangement keeps all 139 first choices. How many second choices does it keep?

#turn(title:"A second choice")
Light blue and powder blue are on shelf five. Light gray, the second choice of light blue, is on shelf six. Could we keep every book together with both of its closest matches?

#strip(("lightblue","powderblue","lightgray").map(chip))
#figcap[Light blue, powder blue and light gray. The first book would have to share a shelf with both of the others.]

Join each book to its two choices. A chain of such links must stay on one shelf, whichever way the arrows point. Following all the links gives just two groups.

#strip(("blueviolet","darkorchid","darkviolet").map(chip))
#figcap[Blue violet, dark orchid and dark violet. Each chooses both of the others. No outside book chooses any of the three.]

Those three form one group. The other *136* books are all connected. We would need a shelf nearly six times as long as the one we have.

Keep every first choice. How many of the 139 second choices must we give up?

#turn(title:"Twelve missed requests")
#let optimum=json("/maps/results/packing-bound.json")
#let packing=optimum.attaining_packing.map(row=>row.map(i=>votes.groups.at(i).members).flatten())
#align(center)[#case(packing,slots:24,size:8.8pt,height:15pt)]
#figcap[Every book shares a shelf with its first choice. Twelve books have their second choice on a different shelf.]

The original packing kept 66 second choices. We tried swapping groups, sometimes accepting a loss so that a later swap would fit. The best of ten runs kept 126.

The packing above keeps *127*. To rule out 128, we only need to consider arrangements that lose at most eleven requests.

Draw one link between two groups if either makes a second request of the other. Set six links aside. Only 935 cuts of the remaining links lose at most eleven requests and leave pieces small enough to fit. Restoring the six links and trying to fit the pieces on six shelves rules out all 935.

One condition matters. We have kept the 42 groups intact throughout. Giving up a first choice might buy several second choices.

#turn(title:"A map of the 139 books")
Suppose we leave the books in alphabetical order and put a color index on the end of the bookcase. Each book gets one dot.

On a shelf, four books can’t all touch slate gray. On a page they can surround it.

#let square(name)=swatch(chip(name),w:31pt,h:31pt)
#align(center)[#grid(columns:(31pt,)*3,gutter:1pt,[],square("dimgray"),[],square("gray"),square("slategray"),square("steelblue"),[],square("lightslategray"),[])]
#figcap[Slate gray in the middle. From the top clockwise, dim gray, steel blue, light slate gray and gray.]

Suppose we draw all 139 colors as dots. Can we make the distance between *any two* dots tell us how different the two covers are?

View the three Oklab coordinates from a fixed direction. Two colors along the same line of sight coincide on the page. A pair perpendicular to that direction keeps its full distance.

Turn the view a little and try again. Each of 139 books pairs with 138 others. That counts each pair twice, giving us $(139 times 138) div 2 = 9,591$ distances to compare.

#ask[If the two lists of distances agree closely overall, would you trust the map to find the closest color to yellow?]

#turn(title:"Which dot is closest to yellow?")
For each view, compare the 9,591 distances in Oklab with the corresponding distances on the page. Pearson’s correlation reaches 1 if the two lists agree up to a positive scale and a constant shift.

We kept the four views with the highest correlations, tried five small random turns of each, and repeated. The best view we found scored *0.973*.

#import "/maps/cover-plot.typ": plot
#plot("pearson",marks:("yellow",))
#figcap[Yellow is circled at right. The closest dots above it are so tightly packed that we need the coordinates to tell them apart.]
#strip(("yellow","lightcyan","greenyellow").map(chip),h:24pt)
#figcap[Yellow · light cyan · green yellow]

The nearest dot to yellow is light cyan. Yellow’s closest color, green yellow, comes *fourteenth*. In fact, only #views.maps.pearson.first of the 139 dots have the right nearest neighbor.

#turn(title:"How yellow lost its neighbor")
Here are the two closest dots to yellow on the page, together with green yellow, its closest match in Oklab. The distances come from the coordinates used to draw the map.

#strip(("yellow","lightcyan","honeydew","greenyellow").map(chip))
#figcap[From left to right, yellow, light cyan, honeydew and green yellow.]

#tabcap[Distances from yellow, in Oklab units before scaling the drawing.]
#table(columns:(1fr,auto,auto), [From yellow],[In Oklab],[On the page],rule,
  [Light cyan],[0.21192],[0.07497],
  [Honeydew],[#calc.round(views.yellow.honeydew.original,digits:5)],[0.07505],
  [Green yellow],[0.09803],[0.09728])

Green yellow barely moves toward yellow in the projection. Light cyan loses nearly two thirds of its distance. Most of that separation was along our line of sight.

There are 9,591 pairs, but yellow has only one closest match. A good fit to the whole list leaves room for a different color to take its place.



#turn(title:"Four books and six pairs")
Perhaps the error with yellow came from asking for every distance. Suppose we only need to know whether to look nearby for a book. A shelf gives us the simplest test of that idea.

Take the four books we started with. Label them A through D in the order that kept the blues together. Call two books near if they sit side by side. Call the other pairs far.

#let four(order)=grid(columns:(1fr,)*4,gutter:2pt,..order.clusters().map(k=>[
  #swatch(chip(books.at("ABCD".position(k))),w:100%,h:32pt)
  #align(center,k)]))
#four("ABCD")
#figcap[A–D follow the opening shelf with the blues together.]

#tabcap[Three touching pairs and three separated pairs.]
#table(columns:(1fr,1fr),[Near],[Far],rule,[AB, BC, CD],[AC, AD, BD])

Can you rearrange the four books so that *every* near pair becomes far and every far pair becomes near?

For instance, starting with A followed by D takes care of one pair. But then A is at the end. Where could you put C?

#turn(title:"All six answers reverse")
#four("ABCD")
#four("CADB")
#figcap[The second order reverses all six adjacency answers.]

The first shelf joins AB, BC and CD. The second joins AC, AD and BD. Pick any of the six pairs at random. If I tell you whether it touches on one shelf, you know for certain whether it touches on the other.

There are three yeses and three nos. Knowing the answer on the first shelf removes one bit of uncertainty about the second. This quantity is called *mutual information*. It’s just as high when every answer flips as when every answer stays the same.

For the 139 covers we split each list of distances into four bands, from short to long. We repeated the search for a viewing angle, this time maximizing the information one band gives about the other.

This time #views.maps.bits.same_band of 9,591 pairs stayed in the same band. Most answers agreed. Even so, only #views.maps.bits.first books kept their closest match. We gave all pairs the same vote.

#turn(title:"Look for plum")
Now let each dot move independently. Give close colors more say in where each dot belongs. This is the idea behind #link("https://jmlr.org/papers/v9/vandermaaten08a.html")[t-SNE], developed by Laurens van der Maaten and Geoffrey Hinton.

#plot("tsne",marks:("plum","thistle"))
#figcap[Plum on the left and thistle on the right, circled. Both maps use the same 139 covers.]

For each cover, look at the nearest dot. How often did we get its closest Oklab match? The high-correlation view got *39* right. This map gets *90*.

Yet thistle, plum’s closest match, is only *46th* on this map. The nearest dot to plum is violet.

#strip(("plum","thistle","violet").map(chip),h:25pt)
#figcap[Plum · thistle (0.08111 away) · violet (0.08124 away)]

Would you count that as a bad miss? If we had to find a substitute for a missing cover, we might be quite happy with violet.
