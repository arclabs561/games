#import "design.typ": *
#show: study
#set text(size:11.5pt)
#set par(leading:.5em,spacing:.85em)
#let swatch(c,w:60pt,h:44pt)=rect(width:w,height:h,fill:rgb(c),stroke:none)
#let frames=json("assets/mapframes.json")
#let map(n)=grid(columns:(4pt,)*20,gutter:0pt,..frames.at(str(n)).hex.map(c=>swatch(c,w:4pt,h:4pt)))
#let shelf(row)=grid(columns:(1fr,)*139,gutter:0pt,..row.palette.map(c=>swatch(c,w:100%,h:28pt)))
#start(18,"Maps","Which gray is brighter?")

Suppose we arrange books by the color of their covers. Before deciding which colors belong together, try comparing these two gray squares.

#grid(columns:(1fr,1fr),gutter:0pt,
rect(width:100%,height:92pt,fill:rgb("#171717"),stroke:none,align(center+horizon,swatch("#888888",w:42pt,h:42pt))),
rect(width:100%,height:92pt,fill:rgb("#f1f1f1"),stroke:none,align(center+horizon,swatch("#888888",w:42pt,h:42pt))))
#caption[Both small squares are \#888888.]

The dark surround can make its square look brighter. This is simultaneous brightness contrast. Even with identical covers, putting a book beside a different neighbor can change how it looks.

So a distance between two colors has a limitation from the beginning. It leaves out their surroundings. We can still use it to arrange a shelf, but a good numerical score will need a second look.

#caption[#link("https://doi.org/10.1016/j.visres.2020.04.012")[Sinha and colleagues (2020)] study brightness perception. These patches illustrate the effect. We have not tested readers’ preferences for our shelves.]

#turn(title:"What is halfway to white?")
Half as much light sounds like a reasonable answer. Compare it with the gray halfway along Oklab’s lightness coordinate.

#text(size:10.5pt)[Half the luminance of white]
#rect(width:100%,height:46pt,inset:1pt,stroke:.65pt+gray)[#grid(columns:(1fr,)*3,gutter:0pt,..("#000000","#bcbcbc","#ffffff").map(c=>swatch(c,w:100%)))]
#caption[Middle chip approximately \#BCBCBC.]
#text(size:10.5pt)[Halfway in Oklab lightness]
#rect(width:100%,height:46pt,inset:1pt,stroke:.65pt+gray)[#grid(columns:(1fr,)*3,gutter:0pt,..("#000000","#636363","#ffffff").map(c=>swatch(c,w:100%)))]
#caption[Middle chip approximately \#636363.]

Björn Ottosson introduced Oklab in 2020. A color gets three coordinates. $L$ estimates lightness. The other two run roughly from green to red and blue to yellow.

For neutral grays, $L$ is the cube root of relative luminance. Half lightness therefore takes one eighth of the light. The chips above are rounded to displayable sRGB values.

#caption[#link("https://bottosson.github.io/posts/oklab/")[Ottosson’s explanation and definition]. Oklab is his color space. The shelf experiments here use it.]

#turn(title:"Can colors sort themselves?")
Start with a grid of random colors and a collection of 1,000 sample colors. Draw a sample. Find the closest color in the grid. Move that square’s color toward the sample, and let nearby squares follow. Repeat, gradually shrinking the neighborhood.

#align(center)[#grid(columns:(1fr,1fr,1fr),gutter:9pt,map(0),map(100),map(20000),[Start],[100 steps],[20,000])]

The first hundred steps wash the grid out. A broad neighborhood makes many squares move together. Later, individual squares can specialize again.

This is Teuvo Kohonen’s self-organizing map, or SOM. The samples do not arrive with group labels. The map learns a spatial arrangement in which nearby squares tend to resemble each other.

It is tempting to call the last grid better. But better at what? Finding an exact color match and keeping similar matches together could favor different grids.

#caption[#link("https://doi.org/10.1007/BF00337288")[Kohonen (1982)]. This run uses straight-line distances in sRGB, not Oklab. Training colors and initial grid use seeds 0 and 1.]

#turn(title:"The jumble wins one test")
Take 1,000 fresh colors, generated with seed 2. For each, find the two closest squares on each grid. Ask two questions.

#table(columns:(1.6fr,1fr,1fr,1fr),[ ],[Start],[100],[20,000],rule,
[Mean distance to best match],[0.084],[0.341],[0.092],
[Best two share an edge],[0.9%],[98.3%],[87.9%])
#caption[Column headings give training steps. Distances are Euclidean distances in sRGB coordinates between 0 and 1.]

The starting jumble supplies the closest matches. The washed-out grid has the highest neighbor agreement. The final grid trades a little matching accuracy for a much more orderly arrangement.

Neither test says where one cluster ends and another begins. To use a SOM as a clustering method, we would still need a rule for making that division.

Nor does either test measure whether a person likes the picture. That would be another experiment. Here the useful discovery is that two plausible definitions of “better” disagree, even on the same small example.

#turn(title:"One shelf, two objectives")
Now give 139 books different named web colors. Arrange every book in a line. Measure each neighboring pair’s distance in Oklab.

We could minimize the sum of those distances. Or we could minimize the single worst jump. A smooth shelf might mean either.

#let rows=json("assets/shelves.json")
#text(size:10.5pt)[Shortest total]
#shelf(rows.at(1))
#caption[Total 8.133. Worst jump 0.407, black to maroon.]
#text(size:10.5pt)[One-dimensional self-organizing map]
#shelf(rows.at(2))
#caption[Total 8.975. Worst jump 0.322.]

Black gives us a lower bound. Its nearest color in this collection is midnight blue, about 0.322 away. Black must have at least one neighbor on any shelf. Therefore every arrangement contains a jump at least that large.

The map reaches the bound in this run. That proves its worst jump is optimal, although its total is longer. Can we keep the small worst jump without paying so much in total?

#turn(title:"How much does smoothness cost?")
Forbid just one neighboring pair, black and maroon, and solve the shortest-total problem again.

#text(size:10.5pt)[Without that pair]
#shelf(json("assets/constrained.json"))
#caption[Total 8.13896. Worst jump 0.32193.]

The total increases by only 0.069%. The worst jump falls by about 21%, all the way to the lower bound.

Any shelf with a smaller worst jump than the original shortest shelf must break its black–maroon pair. The new shortest shelf subject to that restriction already reaches the bound. It is therefore also shortest among shelves that attain the best possible worst jump.

The SOM offers no guarantee. Across seeds 0 through 19, it reached the bound 18 times. Black’s neighbors spoiled the other two runs.

Change the distance formula and even the tradeoff can disappear. With CIEDE2000, dark slate gray replaces midnight blue as black’s nearest neighbor. The newly optimized shelf minimizes both total and worst jump. Neither formula tells us which shelf people prefer.

#caption[The repeated runs used Oklab and 27,800 updates each. The #link("https://github.com/arclabs561/games/blob/main/maps/results/shelf-distance.md")[CIEDE2000 comparison] uses the same 139 colors. That formula was developed for small color differences; these shelves still need a preference test.]
