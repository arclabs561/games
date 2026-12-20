#import "/tools/study.typ": study
#import "/tools/editions.typ": phone, fitw, visb, vis
#import "cover-plot.typ": plot
#import "bookcase.typ": groups, cuts, regions, case, by-name
#let paper-title = "Sorting a Bookcase by Color"
#set page(header: context {
  if not phone and counter(page).get().first() > 1 {
    let p = here().page()
    let hs = query(heading.where(level:1)).filter(h => h.location().page() <= p)
    let nav = hs.last(default:none)
    set text(size:9pt)
    set par(leading:.25em)
    grid(columns:(auto,1fr),gutter:8pt,align:(left,right),strong(paper-title),
      if nav!=none {link(nav.location(),nav.body)})
    v(3pt)
    line(length:100%,stroke:.45pt)
  }
})
#show: study.with(title: paper-title, game: "Four books, 139 web colors and 697 photographed spines")
#set text(size:if phone {11.6pt} else {11.7pt})
#set par(leading:if phone {.52em} else {.53em},spacing:if phone {.9em} else {.8em})
#set figure.caption(separator:[. #h(.13em)])
#let spines(names,h:32pt)=grid(columns:(1fr,)*names.len(),gutter:0pt,
  ..names.map(name=>rect(width:100%,height:h,fill:rgb(by-name.at(name)),stroke:none)))
#assert.eq(by-name.powderblue,"#b0e0e6")
#let art(body,caption)=figure(kind:image,body,caption:caption)
#show figure.where(kind:table): set figure.caption(position:bottom)
#show figure.caption: set text(size:if phone {10pt} else {10.5pt})
#show figure.caption: set par(justify:false,leading:.42em)
#show figure.caption: it => context if target()=="html" {it} else {block(width:100%,above:4pt,align(left,it))}
#let data = json("results/maps.json")
#let comparison = json("results/shelf-distance.json")
#let views = json("results/views.json")
#let num(x) = str(calc.round(x, digits: 3))
#let css = data.css
#assert(css.at("1D SOM").max_jump < css.shortest.max_jump)
#assert(comparison.orders.shortest.CIEDE2000.total > comparison.orders.at("greedy + 2-opt").CIEDE2000.total)

How would you sort a bookcase by color?

Suppose that the end books are powder blue and sienna. There are two places left, one for slate blue and one for slate gray. Would you keep the blues together?

#let quartets=json("results/quartets.json")
#let extreme=quartets.largest_regret
#let labeled(order,labels)={
  grid(columns:(1fr,)*4,gutter:0pt,..order.map(c=>rect(width:100%,height:21pt,stroke:.35pt+rgb("#848484"),fill:rgb(by-name.at(c)))))
  grid(columns:(1fr,)*4,align:center,..labels.map(label=>text(size:10pt,label)))
}
#let labels=("powderblue":"Powder blue","slateblue":"Slate blue","slategray":"Slate gray","sienna":"Sienna")
#let library(order,steps,w)=block(width:4*w+3pt,[
  #set par(leading:.36em,spacing:.32em,justify:false)
  #grid(columns:(.5fr,1fr,1fr,1fr,.5fr),align:center,[],
    ..steps.map(step=>text(size:if phone {8.6pt} else {10.5pt},step)),[])
  #grid(columns:(w,)*4,gutter:1pt,align:center+horizon,
    ..order.map(k=>rect(width:w,height:w*2.25,fill:rgb(by-name.at(k)),inset:0pt,stroke:none)))
  #grid(columns:(w,)*4,column-gutter:1pt,align:center,..order.map(k=>text(size:if phone {8.6pt} else {10pt},labels.at(k))))
])
#let width=if phone {30pt} else {42pt}
#art(visb(grid(columns:2,column-gutter:if phone {16pt} else {36pt},align:center,
    library(("powderblue","slateblue","slategray","sienna"),("0.3724","0.1557","0.1584"),width),
    library(("powderblue","slategray","slateblue","sienna"),("0.2847","0.1557","0.2490"),width))),
  [*The two ways to fill the gap.* Each number measures the step between the two spines below it. We use straight-line distance in Oklab, a three-dimensional color space. The largest step in either arrangement is between the two blues.]) <opening>

Add the three steps and the left shelf wins, 0.6865 against 0.6894. Judge the shelf by its most abrupt change and the right shelf wins, 0.2847 against 0.3724.

The middle step is the same in both directions. Moving slate gray to the left saves 0.0877 at one end and costs 0.0906 at the other. The two changes almost cancel. We can reduce the largest step by nearly a quarter for an increase of less than half a percent in the total.

*Why four books?* With three books we can always omit the most distant pair. The two remaining steps give both the smallest sum and the smallest maximum. Four is the first size at which the two criteria can disagree. We chose these four because a single swap shows the disagreement. Even if we let the end books move, neither score can be improved.

Among #link(<four-sets>)[all four-book selections] from 139 named web colors, the two criteria disagree about once in fifteen. On #link(<photos>)[photographed spines] the first difficulty is deciding which color to assign to the book. Even with solid colors there is a third question. How much of the shelf would we search to #link(<ivory>)[find a book we remember as ivory]?

#block(above:1.2em)[
  #set text(size:10.5pt)
  #set par(justify:false,leading:.42em)
  *The whole bookcase.* #link(<line-map>)[Learning an order] · #link(<packing>)[Fitting six shelves] · #link(<square-map>)[Clustering a grid] · #link(<projection>)[Drawing a color index] · #link(<checks>)[Data and calculations]
]

= The effect of a neighbor

#block(breakable:false)[
Our first assumption is that the color we record for each book stays the same wherever we put it. Does the same gray look equally bright on these two backgrounds?

#art(visb(block(width:if phone {253pt} else {326pt})[
#grid(columns: (1fr, 1fr), gutter: 0pt,
  rect(width: 100%, height: 85pt, fill: rgb("171717"), stroke: none,
    align(center + horizon, rect(width: 36pt, height: 36pt, fill: rgb("888888"), stroke: none))),
  rect(width: 100%, height: 85pt, fill: rgb("f1f1f1"), stroke: none,
    align(center + horizon, rect(width: 36pt, height: 36pt, fill: rgb("888888"), stroke: none))))
#v(5pt)
#grid(columns:(1fr,1fr),gutter:0pt,
  ..("#171717","#f1f1f1").map(bg=>rect(width:100%,height:48pt,inset:0pt,fill:rgb(bg),stroke:none,
    align(center+horizon,rect(fill:rgb("#888888"),width:100%,height:18pt,stroke:none)))))
]),[*Both squares use the same gray.* Below, a continuous strip of that gray crosses the boundary.])

The two centers are #raw("#888888"). The dark surround can make its square appear brighter. This effect, simultaneous brightness contrast, varies with display and viewing conditions. #link("https://doi.org/10.1016/j.visres.2020.04.012")[Sinha and colleagues (2020)] study brightness perception.
]

If a gray spine moves from between two navy books to between two white ones, its neighbors may change its appearance. A calculation that assigns a fixed distance to each pair of colors ignores this effect.

== Which gray goes in the middle?

#let encode(y) = 1.055 * calc.pow(y, 1 / 2.4) - 0.055
#assert(calc.round(255 * encode(0.5)) == 188)
#assert(calc.round(255 * encode(0.125)) == 99)
#let grays(c) = grid(columns:(1fr,)*3,gutter:0pt,
  ..("#000000",c,"#ffffff").map(color=>rect(width:100%,height:30pt,fill:rgb(color),stroke:.3pt+gray)))
#block(breakable:false)[
  Take a black book and a white book. Which gray would you put between them to make the two changes look about equal?

  #art(visb(block(width:if phone {253pt} else {326pt})[
    #grays("#bcbcbc")
    #v(5pt)
    #grays("#636363")
  ]),[*Two candidates for the middle book.* A light meter puts the top gray halfway. Oklab puts the bottom gray halfway.])
]

Imagine a meter that reads 0 for black and 100 for white. The top row reads 0, 50, 100. The first step may look much larger than the second. Oklab estimates how light a surface looks. On that scale the top gray is already 79% of the way to white.

On the gray axis of Oklab, lightness $L$ is approximately the cube root of relative luminance $Y$. To go back to the meter, cube the lightness. Halfway gives $Y=(1/2)^3=1/8$. The meter reads just 12.5 for the darker gray.

For an ideal #link("https://www.w3.org/TR/css-color-4/#predefined-sRGB")[sRGB display] the channel value above the linear branch is $s = 1.055 Y^(1/2.4) - 0.055$. Rounding $255s$ gives 188 and 99 for the two grays, or #raw("#BCBCBC") and #raw("#636363"). The printed values are approximate because the transformation uses rounded coefficients.

== Why use Oklab throughout?

#link("https://bottosson.github.io/posts/oklab/")[Björn Ottosson’s Oklab (2020)] represents each color by its lightness and two coordinates running roughly from green to red and from blue to yellow. It was designed to make steps of equal length correspond more closely to changes of similar apparent size than steps in sRGB do. Both use the same reference white, D65.

We want to use one geometry for three operations. We measure the distance between covers, average the colors assigned to a shelf and project the points onto a page. In a Euclidean space the arithmetic mean minimizes the sum of squared distances to a group. CIEDE2000 gives us a way to compare two colors, but its formula doesn’t give us that same rule for computing a group center.

We use Oklab so that the same distances enter all three calculations. We repeat the ordering problem with CIEDE2000 to see how much depends on that choice.

== What were the scales built to measure?

Consider a light blue book next to a pink one. In a black-and-white photograph they might almost disappear into each other. Their relative luminances on an ideal sRGB display are 0.6371 and 0.6327. On the lightness scale we used to order them, the numbers are 0.8562 and 0.8677. Even the order of these two books changes.

#art(visb(block(width:if phone {240pt} else {304pt})[
  #grid(columns:(1fr,1fr),gutter:0pt,
    rect(width:100%,height:39pt,fill:rgb(by-name.lightblue),stroke:none),
    rect(width:100%,height:39pt,fill:rgb(by-name.pink),stroke:none),
    rect(width:100%,height:39pt,fill:rgb("#d1d1d1"),stroke:none),
    rect(width:100%,height:39pt,fill:rgb("#d0d0d0"),stroke:none))
]),[*Light blue and pink.* Below each is the nearest eight-bit gray of the same luminance. The gray values differ by one step, 209 against 208.])

*Arranging samples.* In his #link("https://library.si.edu/digital-library/book/atlasmunsellcol00muns")[1915 atlas], Albert Munsell organized painted samples by hue, value and chroma. Hue distinguishes a blue from a red. Value runs from dark to light. Chroma describes how far the color departs from a neutral gray at that value. An atlas can give each sample an address, but a single shelf has to decide which part of the address comes first.

*Matching lights.* Another line of work began with a different task. Adjust a mixture of lights until it matches a test patch. The #link("https://cie.co.at/eilvterm/17-23-045")[1931 CIE standard observer] encodes color matching with three values, $X,Y,Z$. The second is proportional to luminance. Two spectra can produce the same three values, so a match under those conditions need not imply that two objects reflect the same spectrum. Under a change of lighting their colors can part company.

*Variation in repeated matches.* A system can predict a match and still give a poor measure of a near miss. In 1942 #link("https://doi.org/10.1364/JOSA.32.000247")[David MacAdam] reported over 25,000 matches made by a single observer. He held luminance fixed and measured the scatter of repeated settings. The ellipses summarizing that scatter changed size and orientation across the chromaticity diagram. A step of fixed length on the diagram could be large compared with the scatter in one direction and small in another.

The distinction matters here. Sorting by the sum of the steps assumes that we can compare a change between blues at one end of the shelf with a change between reds at the other.

*Measuring a difference.* In 1976 the CIE adopted two more nearly uniform spaces, CIELAB and CIELUV. A straight-line distance in #link("https://cie.co.at/eilvterm/17-23-076")[CIELAB] is one possible answer. CIEDE2000 instead adjusts the contributions of lightness, chroma and hue according to the pair being compared. Oklab, which Ottosson introduced for image processing in 2020, changes the coordinates and again uses a straight line.

== Five neighbors for indigo

The four spines in @opening come from the #link("https://www.w3.org/TR/css-color-4/#named-colors")[CSS named colors]. There are 148 names for 139 distinct colors. Gray and grey, for example, specify the same value. We use one book per distinct color.

Which of the other 138 colors is closest to indigo? For sRGB we measure straight-line distance between the stored red, green and blue values. For linear RGB we first undo the encoding so each channel is proportional to light.

#let rulers=views.rulers
#let display=("Purple","Dark slate blue","Navy","Dark blue","Midnight blue")
#block(breakable:false)[
  #figure(table(columns:(auto,auto,1fr,auto),align:(left+horizon,center+horizon,left+horizon,right+horizon),inset:3pt,
    table.hline(),table.header([Measure],[Pair],[Closest to indigo],if phone [Same as \ Oklab] else [Same as Oklab]),table.hline(),
    ..rulers.pairs().enumerate().map(((i,entry))=>{
      let (label, row)=entry
      ([#label],vis(box(width:if phone {49pt} else {82pt})[#spines(("indigo",row.indigo),h:23pt)]),
       [#display.at(i)],[#row.agreement/139])
    }).flatten(),table.hline()),
    caption:[*Indigo has five different nearest neighbors.* Indigo is on the left in each pair. For the last column we repeat the calculation for all 139 colors. In 78 cases sRGB and Oklab select the same neighbor. These counts compare formulas. No human judgments enter the calculation.])
]

We chose indigo because all five answers differ. For light blue all five formulas select powder blue. Thus light blue contributes one to the 78 in the first row, and indigo contributes zero. In Oklab, midnight blue beats dark slate blue for indigo by only 0.000105, a margin too small to judge from these swatches.

We used D65 as the reference white throughout. For each color, we counted a match if the Oklab neighbor was among the nearest alternatives under the other measure. The only tie within $10^(-12)$ occurred for dark gray in linear RGB.

= Three books settle a disagreement <three>

Take a shelf of just three books, black, midnight blue and dark slate gray. We’ll compare Oklab with another color-difference formula, CIEDE2000. Every order uses two of the three pairs. Reversing a shelf changes neither total. There are therefore only three totals to compare under each formula.

#art(visb(block(width:if phone {235pt} else {292pt})[#spines(("black","midnightblue","darkslategray"))]),[*The shortest order in Oklab.* Black and dark slate gray occupy the ends. Midnight blue is adjacent to both.])

#figure(table(columns: (1fr, auto, auto), stroke: none, inset: 5pt,
 table.hline(), table.header([Pair], [Oklab], [CIEDE2000]), table.hline(),
 [Black–midnight blue], [0.322], [27.325],
 [Black–dark slate gray], [0.405], [24.308],
 [Midnight blue–dark slate gray], [0.181], [27.230], table.hline()),caption:[*The three possible steps.* Compare the rankings down each column. The units differ between columns.])

Each order costs the sum of all three distances minus the one pair we leave out. To minimize the total, leave out the costliest pair. This works for any three books with symmetric pair costs, even if the triangle inequality fails.

In Oklab, omit black–dark slate gray. The order black–midnight blue–dark slate gray totals about $0.322+0.181=0.503$. In CIEDE2000, omit black–midnight blue. The order black–dark slate gray–midnight blue totals about $24.308+27.230=51.538$. Rounded terms need not sum to the rounded full-precision result.

The units differ, but we can compare the rankings. The costliest pair in Oklab is the cheapest in CIEDE2000. Multiplying every Oklab distance by a positive constant could never do this.

#link("https://doi.org/10.1002/col.1049")[Luo, Cui and Rigg (2001)] describe the development of CIEDE2000 for small color differences. We use the implementation notes and tests of #link("https://doi.org/10.1002/col.20070")[Sharma, Wu and Dalal (2005)]. The steps between black and saturated colors here are much larger than the differences the formula was designed for.

= A shelf has more than one objective

Let $n >= 2$ distinct colors have a symmetric, nonnegative difference $d(i,j)$. An ordering $pi$ lists each color once. Define its total change $S$ and largest change $B$ by

$ S(pi) = sum_(r=1)^(n-1) d(pi_r, pi_(r+1)), $
$ B(pi) = max_(1 <= r < n) d(pi_r, pi_(r+1)). $

The ends are free. The last book is not adjacent to the first. Minimizing $S$ is a shortest Hamiltonian path problem, meaning a shortest path visiting every vertex exactly once. Minimizing $B$ is its bottleneck version. A shelf that sacrifices several modest steps to avoid one abrupt step can win the second problem and lose the first.

== How often do the two criteria disagree? <four-sets>

A shelf of web colors is easy to reproduce. It tells us little about how often each color occurs on an actual bookcase. We start by giving each of the 139 colors the same chance of appearing.

First we can check the claim about @opening. Powder blue is closest to slate gray (0.2847), followed by slate blue (0.3724) and sienna (0.3850). Powder blue needs at least one neighbor, so the largest step must be at least 0.2847. The order on the right attains that bound.

If powder blue is beside slate gray, we cannot also join slate gray to both remaining books. That would give it three neighbors. The cheapest possible remaining steps cost 0.1557 and 0.2490, attained on the right. Otherwise the cheapest step out of powder blue costs 0.3724. The two cheapest remaining steps cost 0.1557 and 0.1584, attained on the left. This proves the minimum total without trying all twelve orders.

Choose four distinct colors uniformly without replacement from our 139. Each of the $binom(139,4)=14,891,626$ subsets has the same probability. For the four-book counts we round the Oklab distances to the nearest billionth before summing. We can then compare integer costs, including ties, for all twelve orders of each subset.

Write $B_min$ for the minimum possible largest step. Among the orders of minimum total, let $B_S$ be the smallest largest step. The difference $D=B_S-B_min$ measures the penalty for insisting on minimum total. Taking the best tie ensures that $D>0$ only when the two requirements are incompatible.

#assert.eq(quartets.quartets,14891626)
#assert.eq(quartets.conflicts,1015926)
#figure(table(columns:(1fr,auto,auto),align:(left,right,right),inset:4pt,table.hline(),
  table.header([Penalty $D$],[Subsets],[Share]),table.hline(),
  [$D=0$],[13,875,700],[93.178%],
  [$0 < D <= 0.025$],[713,335],[4.790%],
  [$0.025 < D <= 0.05$],[230,817],[1.550%],
  [$0.05 < D <= 0.10$],[70,052],[0.470%],
  [$D>0.10$],[1,722],[0.012%],table.hline()),
  caption:[*The cost of insisting on the smallest sum.* Every count includes each subset once, regardless of how many of its orders are optimal.])

The two criteria conflict on 1,015,926 subsets, about one in fifteen. How unusual is the opening example? Its penalty is 0.0877. Only 1,722 sets have a penalty above 0.10. These counts use the rounding convention above.

== Two meanings of a difficult shelf

#block(breakable:false)[
  If the difficulty is an unavoidable large step, the extreme set consists of black, light yellow, ivory and white. Even the nearest of the other three books is 0.993 from black. The same order minimizes both criteria.

  #art(visb(block(width:if phone {250pt} else {312pt})[#labeled(quartets.largest_bottleneck.minimum_total.order,("Black","Light yellow","Ivory","White"))]),[*The largest unavoidable step.* Even the closest of the other three colors is almost a full unit from black. The same order minimizes both scores.])
]

The largest conflict occurs on four other sets. All four contain black, fuchsia and slate gray. The fourth color is green yellow, lime green, medium spring green or spring green. Of the four, the set with green yellow requires the smallest increase in total to eliminate the penalty.

#art(visb(block(width:if phone {254pt} else {352pt})[
  #labeled(extreme.minimum_total.order,("Black","Fuchsia","Slate gray","Green yellow"))
  #v(5pt)
  #labeled(extreme.minimum_bottleneck.order,("Black","Slate gray","Fuchsia","Green yellow"))
]),[*One of four sets maximizing the penalty.* The upper shelf minimizes the total. The lower shelf minimizes the largest step.])

*Checking the four books by hand.* Black’s three possible neighbors are slate gray (0.5933), fuchsia (0.7722) and green yellow (0.9424). The lower shelf attains the smallest possible maximum, 0.5933.

If black is in the interior, its two steps already cost at least 1.3655 to four decimal places. Even the cheapest remaining step, 0.3368, puts the total above 1.70. Starting with black and green yellow costs at least 1.68 in all. This leaves the two starts in the figure. With each start fixed we can try both orders of the last two books. The figure shows the cheaper continuation in each case.

The total rises from 1.51529 to 1.51839. Paying 0.0031 eliminates a jump of 0.7722 and brings the largest step down by 0.1789. The set containing ivory has a larger unavoidable step with no such tradeoff. It raises a different question. What would it cost to #link(<ivory>)[find ivory among the near-whites]?

== What color is a printed spine? <photos>

#let photos=json("results/spines.json")
#let panel-ids=("1040","1317","581","867")
#let sample=panel-ids.map(id=>photos.books.find(r=>r.id=="train/"+id+".webp"))
#let initials=("A","B","C","D")
#assert.eq(photos.books.len(),697)
#assert.eq(photos.analysis.examples.first().ids,sample.map(r=>r.id))
#let paint(v)=oklab(v.at(0)*100%,v.at(1),v.at(2))
#let colorbox(v)=rect(width:100%,height:15pt,fill:paint(v),stroke:.3pt+gray)
#let mixture(row)=grid(columns:row.counts.map(n=>n*1fr),gutter:0pt,..row.centers.map(colorbox))
#block(breakable:false)[
  The four books in @opening had solid spines. Here are four photographs from our first random draw. What color would you assign to C?

  #art(visb(grid(columns:(15pt,if phone {235pt} else {340pt}),align:left+horizon,row-gutter:5pt,
    ..panel-ids.enumerate().map(((i,id))=>(strong(initials.at(i)),
      image("data/spines/"+id+".webp",width:100%,alt:"Photograph of book spine "+id))).flatten())),
    [*Four spines from the first draw.* Unaltered crops 1040, 1317, 581 and 867 from #link(photos.source.url)[Seferehov spines, Ami Heines], #link("https://creativecommons.org/licenses/by/4.0/")[CC BY 4.0]. Letters follow the sorted file IDs.]) <real-spines>
]

The title of _The Knight’s Tale_ appears in light letters on a dark band. A pink panel carries the publisher’s name. A pale wedge above the book is also in the crop. Reading the title makes it easy for us to pick out the dark spine. A program counting colors doesn’t have that information.

We took one pixel at the center of each cell of a 64 by 12 grid, with 64 divisions along the long axis. We treated the recorded colors as sRGB and converted all 768 pixels to Oklab. We then represented each crop in three ways.

+ *Mean.* Average the 768 Oklab positions.
+ *Dominant color.* Partition the pixels into three groups by k-means and use the center of the largest group.
+ *Palette.* Keep all three centers and the fraction of pixels assigned to each.

#block(breakable:false)[
  #art(visb(grid(columns:(18pt,if phone {38pt} else {50pt},if phone {54pt} else {66pt},if phone {105pt} else {162pt}),gutter:5pt,align:center+horizon,
    [],text(size:10pt)[Mean],text(size:10pt)[Dominant],text(size:10pt)[Palette by area],
    ..sample.enumerate().map(((i,row))=>(strong(initials.at(i)),colorbox(row.mean),colorbox(row.centers.first()),mixture(row))).flatten())),
    [*Three ways to describe a spine.* The palette strips show proportions. They discard the positions of the letters and artwork.])

  In C, the pale group accounts for 353 samples, the dark group for 271, and the remaining group for 144. The largest group need not even occupy half the picture. In this case it describes much of the background outside the spine.
]

Using the mean, the shortest order is A–B–C–D. Using the dominant color, it is A–B–D–C. Which part of the difference comes from the type, and which from the background? We can test one source of error by excluding the edges of each photograph.

*Comparing palettes.* For each center in one palette, find its nearest center in the other. Average these distances, weighting each by the fraction of the first picture it represents. Repeat in the opposite direction and average the answers. What does this rule miss?

#let bands(fracs)=grid(columns:fracs,gutter:0pt,
  ..(black,white).map(c=>rect(width:100%,height:18pt,stroke:.45pt+black,fill:c)))
#art(visb(block(width:if phone {245pt} else {310pt})[
  #set text(size:10pt)
  #grid(columns:(36pt,1fr,36pt),align:center+horizon,gutter:4pt,
    [90%],bands((9fr,1fr)),[10%],
    [10%],bands((1fr,9fr)),[90%])
]),[*Two spines with the same colors.* Imagine white lettering on black and black lettering on white. The strips give the fractions of ink and background. On both strips every color has an exact match on the other strip.])

The nearest-center rule gives zero. It allows the smaller black area to account for all the black on the other spine. A different rule requires each part of the second spine to be used exactly once.

Match a tenth black to black and a tenth white to white. The remaining eight tenths must go from black to white. If that trip costs one unit, the least possible cost is 0.8. With just these two colors and black fractions $p$ and $q$, the cost is $abs(p-q)$.

For the photographs we allow each group of pixels to split among several destinations. Charge each unit of area the Oklab distance between its starting and ending colors. Minimizing the total gives the #link("https://doi.org/10.1023/A:1026543900054")[earth mover’s distance]. Neither rule knows where the lettering sits.

== Ten thousand small shelves

The #link(photos.source.url)[Seferehov collection] contains 697 crops from three readers’ photographs of Israeli street libraries and a home. We pooled both published splits for color measurement. The sampling unit is a file. Two photographs can depict the same book.

We sampled four distinct files uniformly, repeated this 10,000 times with seed 18 and used the same selections for every comparison. For each selection we checked all twelve orders. As with the named colors, a conflict means that no order minimizes both the sum and the largest step.

#figure(table(columns:(1fr,auto,auto),align:(left,right,right),inset:4pt,table.hline(),
  table.header([Representation],[Conflicts],[95% interval]),table.hline(),
  [Mean],[501 (5.01%)],[4.60–5.46%],
  [Dominant],[397 (3.97%)],[3.60–4.37%],
  [Nearest centers],[926 (9.26%)],[8.71–9.84%],
  [Transport],[624 (6.24%)],[5.78–6.73%],table.hline()),
  caption:[*How often the two criteria conflict in 10,000 draws.* Wilson intervals describe Monte Carlo sampling error for this collection. They do not estimate the variation across libraries, photographers or lighting conditions.])

Keep the objective fixed at minimum total. In 5,512 draws the mean and dominant color had *no shortest order in common*, allowing for reversals and ties. Comparing the mean with the nearest-center rule gave 8,212 such draws. The 95% intervals are 54.14–56.09% and 81.36–82.86%.

*A check on borders.* We repeated these two comparisons on the central half of each image dimension, keeping one quarter of the area. The rates fell to 47.83% and 78.69% (95% intervals 46.85–48.81% and 77.88–79.48%). Cropping changes how much background, lettering and artwork we see. It cannot separate their effects.

#let transport=json("results/transport.json")
#assert.eq(transport.order_changes.palette_to_transport.no_shared_shortest_order.count,7729)
*Changing only the comparison.* Return to the full images. Keep the very same pixels, centers and proportions. The two palette rules have no shortest order in common in 7,729 draws (77.29%, 95% interval 76.46–78.10%). Transport and the mean disagree in only 2,979 draws (29.79%, 28.90–30.69%). Why are those two closer?

Every way of moving the color mass has the same average displacement vector, the difference of the means. Its length is at most the average length traveled, by the triangle inequality. Thus the distance between the means is a lower bound on the transport cost. This inequality alone cannot guarantee that the two rules will rank shelves alike.

The photograph of C leaves a choice even before we start sorting. For the rest of the paper we use solid colors so that we can vary the ordering rule while keeping the measurements fixed.

== From a sample to the full collection

What difference does it make which books we own? Suppose one book is black. We sample $k-1$ others uniformly without replacement, with $2 <= k <= 139$. Rank the other 138 colors by distance from black, breaking ties in a fixed order. If $R$ is the best rank sampled, then for $0 <= r <= 138$,

$ Pr(R > r) = binom(138-r,k-1) / binom(138,k-1). $

All $k-1$ draws must come from outside the first $r$ positions. In particular, on a ten-book shelf containing black, the probability of including its closest match, midnight blue, is $9/138$. A statement about black’s nearest neighbor on the full shelf need not describe even a typical subset of that same palette.

== Moving one book

Now take all 139 colors. We minimize the sum of the 138 steps using unrounded Oklab distances. The shortest shelf has a total of 8.133. Its largest step, 0.407, comes first.

#block(breakable:false)[
Black starts the shortest shelf. Maroon comes second, while midnight blue is book 135, between indigo and navy. Move midnight blue to the second spot and close the gap. Only three links change.

#figure(table(columns:(1fr,auto),inset:3pt,table.hline(),
  table.header([Pairs removed],[Cost]),table.hline(),
  [Black–maroon, indigo–midnight blue, midnight blue–navy],[0.562],
  table.hline(),[*Pairs added*],[],table.hline(),
  [Black–midnight blue, midnight blue–maroon, indigo–navy],[0.727],table.hline()),caption:[*Moving midnight blue changes three pairs.* The cost in each row is the sum of the three distances, rounded after adding.])
]

Moving midnight blue reduces the first step but adds 0.165 to the sum. Before trying other moves we can work out how small the largest step could possibly be.

*Proposition.* Consider a shelf of at least two books with symmetric pair costs. For each book $i$, let $m_i$ be the cost of its cheapest neighbor. The largest step $B(pi)$ of any order $pi$ satisfies

$ B(pi) >= max_i m_i. $

*Proof.* Every book has at least one neighbor, including a book at an end. An edge incident to book $i$ costs at least $m_i$. The largest edge on the shelf is at least that incident cost. This holds for every $i$, so it holds for their maximum. #h(1fr)$square$

Black’s nearest match is midnight blue at 0.321933. If we can keep every step at or below that distance, no rearrangement can do better on the largest step.

== Moving neighboring colors together <line-map>

Suppose we lay out 139 color samples in a line and file each book at its closest sample. We can match every book exactly by copying its color onto one sample. That still leaves every possible order of the books. How can we get the samples themselves into a useful order?

Pick a book at random. Move the best matching sample partway toward the book’s color. Move neighboring samples toward it by smaller fractions. Repeat, gradually narrowing the neighborhood. Now a single book influences a whole stretch of the line.

This is #link("https://doi.org/10.1007/BF00337288")[Kohonen’s self-organizing map] (SOM) on a line. We can stop at any stage and sort the books by the positions of their best matches.

#let line-jumps=(40,5,0)
#art(visb(block(width:if phone {264pt} else {382pt})[
  #set text(size:if phone {9pt} else {10pt})
  #grid(columns:(40pt,1fr,34pt,31pt),align:(left+horizon,center+horizon,center+horizon,right+horizon),gutter:5pt,
    [Updates],[All 139 books],[Pair],[Step],
    ..views.learning.enumerate().map(((i,row))=>{
      let j=line-jumps.at(i)
      let panel(cs)=grid(columns:(1fr,)*cs.len(),gutter:0pt,..cs.map(c=>rect(width:100%,height:24pt,fill:rgb(c),stroke:none)))
      ([#(("0","2,000","27,800").at(i))],panel(row.palette),panel(row.palette.slice(j,j+2)),[#(("0.511","0.469","0.322").at(i))])
    }).flatten())
]),[*One line at three stages.* The inset pair shows the largest step in each row. The two books occupy positions 41–42, then 6–7, then 1–2. Each row uses every book once.]) <line-stages>

Black and midnight blue were already neighbors at the start. The biggest jump was elsewhere, from forest green to fuchsia. During training black moved away from midnight blue. At 2,000 updates its neighbor Rebecca purple accounted for the largest step. The two original neighbors met again at the end. This time no other step exceeded theirs.

The last order minimizes the largest step. It attains the bound forced by black. The same procedure met the bound in 18 of 20 runs. Black ended up beside navy with seed 11 and beside dark slate gray with seed 15.

#figure(table(columns: (1fr, auto, auto), inset: 4pt,align:(left,right,right),
 table.hline(), table.header([Ordering], [Total], [Largest]), table.hline(),
 ..(("HSV hue","Hue"),("shortest","Minimum total"),("1D SOM","Learned line")).map(((k,name)) => ([#name], [#num(css.at(k).jump)], [#num(css.at(k).max_jump)])).flatten(),
 table.hline()),caption:[*The 138 steps on a full shelf.* Sorting by HSV hue assigns zero to grays, placing them with reds. The learned line is the final order in @line-stages.])

= Can we split the difference? <cost>

Compared with the shortest order, the learned line reduces the worst jump by 21% but adds about 10% to the total. We paid less by moving midnight blue alone. How little would we have to pay if we were free to rearrange all 139 books?

Allow a jump of 0.36, a little more than the lower bound. What does this exclude? We cannot put maroon next to black.

#let first = json("/book/assets/shelves.json").at(1)
#let second = json("/book/assets/constrained.json")
#let strip(row) = grid(columns: (1fr,) * 6, gutter: 0pt,
  ..row.palette.slice(0, 6).map(c => rect(width: 100%, height: 28pt, fill: rgb(c), stroke: none)))
#let score(row) = (
  calc.round(row.ds.sum(), digits: 5), calc.round(calc.max(..row.ds), digits: 5))
#assert.eq(score(first), (8.13336, 0.40717))
#assert.eq(score(second), (8.13896, 0.32193))
#block(breakable: false)[
  Forbid that one pair and minimize the total again. There is no restriction on any other pair.

  #art(visb(block(width:if phone {250pt} else {340pt})[
    #strip(first)
    #v(5pt)
    #strip(second)
  ]),[*The first six books in each order.* Above, black and maroon touch. The total is 8.13336 and the largest step is 0.40717. Below, midnight blue replaces maroon. The total rises to 8.13896 and the largest step falls to 0.32193.])
]

The extra cost is only 0.00560, about 0.069% of the original total. The second shelf already reaches black’s lower bound. A limit of 0.36 therefore gives the same answer as 0.33 or 0.40. Relaxing the limit saves us nothing until we can put maroon back beside black.

*Could a third shelf do better?* Take any shelf. If it contains the black–maroon pair, its largest jump is at least as large as the first shelf’s, and the first shelf has the least possible total. If it omits that pair, the second shelf has the least total among all such shelves _and_ the smallest possible largest jump. Either way, one of the two shelves does at least as well on both counts.

These are the two points of the _Pareto frontier_ for these colors in Oklab. Other arrangements might tie them. The argument needs the two minimum totals, which we obtained with HiGHS using floating-point distances and a reported gap of zero. We can check the largest jumps directly from the saved orders.

*Try it.* Charge the total distance plus $w$ times the largest jump. At $w=0$ the first shelf wins. How soon would you switch? The second shelf costs about 0.00560 more and saves 0.08524 on the worst jump, so the tie is at $w approx 0.0657$.

= When the bound falls short

The nearest-neighbor bound need not be attainable. Consider four abstract colors on a line at coordinates 0, 1, 10, and 11, with ordinary absolute distance. Every point has a neighbor at distance one, so the bound is one. Yet any shelf visiting both pairs must cross from $\{0,1\}$ to $\{10,11\}$ at least once. Every such crossing costs at least nine. The order 0, 1, 10, 11 attains nine, so the true bottleneck optimum is nine.

This example suggests a stronger way to look at a proposed threshold $t$. Draw an edge only when two colors differ by at most $t$. A shelf with largest jump at most $t$ exists precisely when this threshold graph has a Hamiltonian path. A disconnected graph cannot have one. Connectivity is necessary but still insufficient. A four-vertex star is connected, yet a path cannot visit its three leaves without revisiting its center.

The black argument succeeds because there is already a complete shelf meeting the lower bound. Looking only at nearest neighbors would not have established existence.

Count how many covers have only one possible neighbor within the limit. Each needs an end of the shelf. Three such covers would need three ends, and we have only two.

= How many books can sit beside their closest match?

#let neighbors = json("results/neighbors.json")
#let best = neighbors.orders.at("most nearest neighbors")
#assert.eq(neighbors.optimum,134)
#assert.eq(best.score,neighbors.optimum)
For each book, find the other cover closest to it in Oklab. The minimum is unique for each of the 139 covers. Give a book one point if its choice is immediately to either side. The minimum-total shelf scores #neighbors.orders.shortest.score. Keeping black and maroon apart and minimizing again gives #neighbors.orders.constrained.score. Black gains its point, yet the shelf loses one overall.

Draw a line for each requested pair. Two books that choose each other share a line worth two points. A shelf has room for at most two lines at any book.

#block(breakable:false)[
  #figure(table(columns:(1.1fr,1.9fr,auto), inset:3pt,align:(left,left,right),
    table.hline(),table.header([Book],[Requests involving it],[Loss]),table.hline(),
    [Slate gray],[$arrow.l$ Dim gray, gray, steel blue \ $arrow.l.r$ Light slate gray],[2],
    [Midnight blue],[$arrow.l$ Black, indigo \ $arrow.r$ Navy],[1],
    [Orange],[$arrow.l$ Dark orange, goldenrod \ $arrow.r$ Sandy brown],[1],
    [Medium turquoise],[$arrow.l$ Medium aquamarine, turquoise \ $arrow.l.r$ Dark turquoise],[1],
    table.hline()),caption:[*Each book has only two sides.* An arrow points toward the chosen book. Black and indigo choose midnight blue. Midnight blue chooses navy. A double arrow means the two books choose each other. Loss counts the minimum number of requests that must go unfilled.])
]

The four rows share no requested pair, so at least five distinct lines must be missing. Each costs at least one point. Thus $139-5=134$ is an upper bound.

*Construction.* Give up the requests from black, dark orange, dim gray, gray and medium aquamarine. Checking the list of choices shows that each of these lines is worth one point and every book now has at most two lines. Could a loop prevent us from putting the books in order?

No. Suppose there were a loop of at least three distinct books. Every line needs at least one choice, and each book has only one choice to spend. All choices on the loop must therefore point around it in one direction. At every book the outgoing distance is strictly less than the incoming distance. Following the loop would bring us back to the first distance with a strictly smaller value.

The remaining pieces are paths, including isolated books. Lay each path out in order, then put the paths end to end. All 134 remaining requests are met.

#block(breakable:false)[
  #let join(i)={
    let a=best.order.at(i)
    let b=best.order.at(i + 1)
    neighbors.nearest.at(a)!=b and neighbors.nearest.at(b)!=a
  }
  #assert.eq(range(138).filter(join).len(),46)
  #art(visb(block(width:if phone {255pt} else {365pt})[
    #grid(columns:(1fr,)*139,gutter:0pt,..best.palette.enumerate().map(((i,c))=>rect(width:100%,height:32pt,stroke:none,fill:rgb(c))))
    #v(1pt)
    #grid(columns:(1fr,)*139,gutter:0pt,..range(139).map(i=>box(width:100%,height:6pt,stroke:if i < 138 and join(i) {(right:.55pt+black)} else {none})))
  ]),[*A shelf that satisfies 134 requests.* Each tick marks a join between paths. A large jump at a join costs no points.])
]

== How far apart are the near-whites? <ivory>

On the shelf that scores 134, ivory sits next to floral white. Suppose the book we remember as ivory might equally well have been white. White is forty places away. How much shelf would we have to search?

Use the distance from ivory to white, $t approx 0.02002$, as a tolerance. Include every book at most $t$ from ivory, including ivory itself. The same five names qualify in every order. The length of the shortest interval containing them depends on the order.

#let near=neighbors.lookup.thresholds.at(1)
#assert.eq(near.pairs,47)
#assert.eq(near.ambiguous,29)
#let probes=(("shortest","Minimum total"),("1D SOM","Learned line"),("most nearest neighbors","134 matches"),("HSV hue","Hue"))
#let shelf-lookup(key,label)={
  let p=near.orders.at(key).ivory_positions
  let span=p.last()-p.first()+1
  let w=if phone {160pt} else {252pt}
  let dx=w/139
  let x=(p.first()-1)*dx
  grid(columns:(if phone {71pt} else {85pt},w,24pt),gutter:4pt,align:(left+horizon,center+horizon,right+horizon),
    text(size:if phone {9pt} else {10pt},label),
    block(width:w,height:21pt,{
      place(left+top,line(start:(0pt,7pt),end:(w,7pt),stroke:.55pt+gray))
      place(left+top,dx:x,dy:13pt,rect(width:span*dx,height:4pt,stroke:none,fill:rgb("#547487")))
      for pos in p {
        place(left+top,dx:(pos - .5)*dx,line(end:(0pt,11pt),stroke:.85pt+black))
      }
    }),text(size:10pt,str(span)))
}
#art(visb(block(width:if phone {263pt} else {371pt})[
  #set par(spacing:4pt)
  #for (key,label) in probes [#shelf-lookup(key,label)]
]),[*Looking for ivory.* Each tick marks one of the five candidates, floral white, honeydew, ivory, mint cream and white. The bar spans the first through the last candidate, inclusive. The number gives its length in books.])

The shelf with 134 matches puts these books at positions 95, 96, 99, 100 and 139. A single interval must cover 45 positions. A reader who could jump straight to each candidate would inspect only five. The span measures the shortest continuous scan that covers all candidates. We have no measurements of reading time.

#figure(table(columns:(1fr,auto,auto,auto),align:(left,right,right,right),inset:4pt,
  table.hline(),table.header([Order],[Touching],[Mean span],[Widest]),table.hline(),
  ..probes.map(((k,label))=>{
    let row=near.orders.at(k)
    ([#label],[#row.contacts/47],[#calc.round((row.total - 110)/29,digits:1)],[#calc.max(..row.spans)])
  }).flatten(),table.hline()),caption:[*All 139 possible targets.* Of the 47 pairs within tolerance, how many touch? The final columns give the mean and maximum span in books among the 29 targets with at least one alternative.])

For the other 110 targets the interval is one book long in every order. The median over all targets is therefore one even on the shelf where one query spans 134 positions. Changing the tolerance changes who counts. Halving it leaves six targets with alternatives. Doubling it gives 70. We chose the original tolerance from the example, without assuming a threshold for human vision.

The hue order has only five of the 47 close pairs touching. On the shortest shelf, 22 touch. If we want to distinguish adjoining spines, we might prefer fewer such contacts. If we want the candidates within reach, we might prefer more. The two tasks pull in opposite directions.

*What does the sum reward?* For a shelf with $n$ books let $C(t)$ count adjacent pairs at distance at most $t$. A step of length $d$ contributes one to $n-1-C(t)$ until $t$ reaches $d$, then zero. Its area is exactly $d$. Adding the areas gives

$ S = integral_0^infinity (n-1-C(t)) dif t. $

This is the #link("https://www.math.cmu.edu/~gautam/sj/teaching/2020-21/720-measure/pdfs/lec/20201104-l25.pdf")[layer cake formula] for a finite list of steps. Minimizing the sum rewards close contacts across all tolerances. If distinctions near ivory matter most, we can weight that range more heavily.

= Where should a section end?

So far we have treated the bookcase as one long shelf. Suppose instead that it has six shelves, each with room for 24 books. If you remember a book’s color, being sent to the right shelf might be enough. Can we give every book its closest match on that shelf?

Before worrying about the space available, find the smallest bundles that have to stay together. If we group a book with its closest match, what else has to come along?

Draw an arrow from each book to its closest match. Every walk ends at a mutual pair, since the distance must strictly decrease until a step goes straight back. Both ends of each arrow reach the same pair. Grouping books by that final pair satisfies all requests, and splitting a group would break a link. We get exactly *#neighbors.groups.len() groups*, one per mutual pair.

For instance, black and indigo both lead to midnight blue, which leads to navy. Navy and dark blue choose each other. Those five books form one group.

What if we instead join *every* pair within a fixed distance and group books connected by chains of such links? This is single-linkage clustering at a distance cutoff. Below black’s nearest distance, black stands alone. At that distance, the second shelf in @cost supplies a path through all the books. At every greater distance the path is still present. Any cutoff that gives black a companion puts all 139 books in one group.

== Fitting the 42 groups on six shelves

*Fixed order.* Put the 139 books in the minimum-total order. We can vary the lengths of the six rows without changing the sequence. Let $n_j$ count the books on shelf $j$. Write $e_j = 24 - n_j$ for the empty spaces on shelf $j$. Since $e_1 + dots + e_6 = 5$, every row must hold at least 19 books. Each solution in nonnegative integers specifies exactly one set of cuts.

Write five circles for the empty spaces and five bars for the boundaries between rows. Choosing which five of the ten positions contain bars gives $binom(10,5)=252$ ways to cut. We checked all of them for each order.

#figure(table(columns:(1fr,auto,auto),align:(left,right,right),inset:4pt,table.hline(),
  table.header([Order],[Least kept],[Most kept]),table.hline(),
  ..(("shortest","Minimum total"),("constrained","Black and maroon apart"),("1D SOM","SOM on a line")).map(((k,label))=>{
    let row=cuts.fixed_orders.at(k)
    ([#label],[#row.minimum.kept],[#row.maximum.kept])
  }).flatten(),table.hline()),caption:[*The effect of changing the shelf breaks.* A book scores if its closest match sits anywhere on the same shelf. Changing just the cuts can change the score.])

*Free order.* We can keep all 139 matches. Take the 42 groups obtained by following each book’s arrow and keep each group intact. Sort the groups by decreasing size. Try each group on a shelf with room for it, backtracking when the remaining groups cannot fit. Shelves with the same remaining capacity are interchangeable.

#block(breakable:false)[
  #art(visb(block(width:if phone {249pt} else {346pt})[
    #case(cuts.fixed_orders.shortest.maximum.sections,slots:24,size:if phone {9pt} else {13pt},height:13pt)
    #v(10pt)
    #case(cuts.reordered.sections,slots:24,size:if phone {9pt} else {13pt},height:13pt,marked:true)
  ]),[*Two ways to fill six shelves.* Above, the best cuts of the minimum-total order keep 132 matches. Below, the black separators mark the boundaries of the 42 intact groups. This packing keeps all 139.])
]

The first shelf in the second arrangement takes groups of sizes 7, 7, 6 and 3. Five shelves hold 23 books and one holds 24. Every book scores. We can rearrange the books on any one shelf without losing a point.

== What happens if we ask for two matches?

Take light blue. In the packing above, its closest match, powder blue, is with it on shelf five. Its next closest match, light gray, is on shelf six. Could another packing keep both choices for every book?

#assert.eq(cuts.two_choices.components.map(g=>g.len()),(136,3))
#assert.eq(cuts.two_choices.components.last(),("blueviolet","darkorchid","darkviolet"))
Join each book to its two closest matches. If every request is to be met, the ends of a link must go on the same shelf. Following links in either direction now gives only *two groups*, of sizes 136 and 3. The larger group cannot fit on a shelf of 24.

#art(visb(block(width:if phone {196pt} else {226pt})[
  #spines(cuts.two_choices.components.last(),h:29pt)
]),[*Blue violet, dark orchid and dark violet.* Each chooses the other two, and none of the other 136 books chooses any of these three. A third choice would connect the groups.])

There is still a practical question. After giving up a few first choices, how many second choices do we gain?

#let seconds=cuts.two_choices.second_kept
#figure(table(columns:(1fr,auto,auto,auto),inset:3pt,align:(left,right,right,right),
  table.hline(),table.header([Order],[First],[Second],[Total]),table.hline(),
  ..(("reordered","Intact groups"),("shortest","Minimum total"),("constrained","Black and maroon apart"),("1D SOM","Learned line")).map(((k,label))=>{
    let n=if k=="reordered" {cuts.reordered.kept} else {cuts.fixed_orders.at(k).maximum.kept}
    let m=seconds.at(k)
    ([#label],[#n],[#m],[#(n+m)])
  }).flatten(),table.hline()),
  caption:[*Two requests per book.* The middle columns count first and second choices on the same shelf. The last column adds the two counts, out of 278 requests. We use the packing shown above and the cuts that kept the most first choices for each fixed order.])

The learned line gives up seven first choices and gains 57 second choices over the packing shown. But the packing procedure stopped as soon as the groups fit. Could we recover those 57 requests without losing a single first choice?

== Rearranging the groups

Consider the first two shelves, each with 23 books. Neither can accept even the smallest group, which has two books. We can still exchange two groups of equal size, or trade a group of three for a group of two. A move that looks unhelpful may free the space needed for the next one.

Start with the 42 groups intact. Pick two groups at random and try exchanging them. Occasionally try moving just one group to another shelf. Reject any move that exceeds 24 books. Keep improvements and ties. Accept a loss of $d$ requests with probability $exp(-d/T)$, where the temperature $T$ decreases during each round. This is #link("https://doi.org/10.1126/science.220.4598.671")[simulated annealing]. We retain the best packing visited.

We tried two scoring rules. The first counts second choices kept. The second gives a point for each of a book’s five nearest colors on its shelf. Five gives a reader several alternative matches. In both searches, keeping every first choice is compulsory.

#let search=json("results/repack.json")
#let second-run=search.losses.second
#let five-run=search.losses.top_five
#let exact=json("results/packing-bound.json")
#let bundles=neighbors.groups
#let packed=exact.attaining_packing.map(row=>row.map(i=>bundles.at(i).members).flatten())
#assert.eq(packed.map(r=>r.len()),(24,23,23,23,24,22))
#assert.eq(exact.examined,935)
#assert.eq(exact.second_choice_upper_bound,127)
#assert.eq((second-run.best.second_kept,five-run.best.top_five_kept),(126,609))
#figure(table(columns:(1fr,auto,auto),align:(left,right,right),inset:4pt,table.hline(),
  table.header([Packing],[Second / 139],[Top five / 695]),table.hline(),
  [Initial packing],[66],[370],
  [Favor second choice],[#second-run.best.second_kept],[#second-run.best.top_five_kept],
  [Favor top five],[#five-run.best.second_kept],[#five-run.best.top_five_kept],
  [Best second count],[127],[559],table.hline()),
  caption:[*Four packings that keep all 139 first choices.* The last column counts requests, including the first and second choices. Each row describes one packing. Ties in the search use the earliest seed.])

The search for second choices found 122 to 126 over ten runs. The search for five found 574 to 609 of the 695 requests. In the two selected runs, giving up two second choices buys 49 more matches in the first five. The exact result in the last row takes a different argument.

== Can we keep 128 second choices? <packing>

#art(visb(case(packed,slots:24,size:if phone {9pt} else {13pt},height:18pt)),
  [*A packing that keeps 127 second choices.* Each stripe is a book. The numbers give shelf sizes. One of the twelve missed requests runs from cadet blue to light slate gray. Within a shelf we can reorder books freely.]) <exact-packing>

*Proposition.* Among the 139 named colors in Oklab, use six shelves of capacity 24. Require that each book share a shelf with its nearest other color. Then at most 127 books can also share a shelf with their second nearest color.

*Proof by exhaustion.* The packing in @exact-packing shows that 127 is possible. To do better we may lose at most eleven second choices. This small allowance limits what we need to enumerate.

Collapse each of the 42 groups to a vertex whose size is its number of books. Of the 139 second choices, 57 already lie within a group. The other 82 join 46 pairs of groups. Give each pair an edge of weight equal to the number of requests in either direction. Putting the endpoints on different shelves loses exactly that weight.

Set aside six edges to leave a forest, a graph with no cycles. Any packing that loses at most eleven requests also loses at most eleven along the remaining 40 edges. Cut each forest edge whose ends lie on different shelves. Each connected piece left after cutting must fit on a single shelf.

For a branch of a tree, record the size of the piece at its root and the cost of the cuts so far. When we attach a child branch we have two choices. Cut the joining edge and pay its weight, or keep it and add the sizes of the two root pieces. Discard a choice if a piece exceeds 24 books or the cost exceeds eleven. These are the only two possibilities for each edge, so this procedure lists every eligible cut.

There are 75 cuts of weight ten, 860 of weight eleven and none cheaper. For each of these 935 cuts we try every way to put the pieces on six shelves, up to renaming empty shelves. The ends of a cut edge must stay apart. We charge all 46 edges, including the six set aside. No packing meets the allowance. #h(1fr)$square$

If first and second choices count equally, can we keep more than $139+127=266$ requests? The proof relies on keeping every first choice.

= From a line to a grid <square-map>

Meeting 127 second choices still leaves unlike groups side by side. What if we draw a chart of colors and give each shelf one connected region?

As on the line in @line-stages, neighboring samples move together. An interior square now has four neighbors. The grid has 100 adjustable samples. There are still 139 books.

#let side=if phone {7.8pt} else {12pt}
#let stage(row)=grid(columns:(side,)*10,gutter:0pt,
  ..row.palette.enumerate().map(((i,c))=>{
    rect(width:side,height:side,fill:rgb(c),inset:0pt,stroke:none,
      if i==9 {align(center+horizon,rect(width:side*.78,height:side*.78,stroke:.9pt+white))})
  }))
#let at-corner(row)=row.cells.filter(i=>i==9).len()
#assert.eq(groups.stages.map(row=>row.palette.dedup().len()),(42,15,78))
#assert.eq(groups.stages.map(at-corner),(0,29,1))
#art(visb(block(width:30*side+18pt)[
  #set text(size:if phone {9pt} else {10.5pt})
  #set par(leading:.36em,spacing:.52em)
  #align(center)[139 books, one of each color]
  #spines(json("/book/assets/shelves.json").at(1).names,h:21pt)
  #v(6pt)
  #grid(columns:(side*10,)*3,column-gutter:9pt,row-gutter:5pt,align:center,
    [Start],[1,000 updates],[27,800 updates],
    ..groups.stages.map(stage),
    ..groups.stages.map(row=>[#row.palette.dedup().len() colors shown]))
]),[*The books stay the same. The samples change.* The strip shows all 139 spines once. We draw each square in the book color closest to its current sample. At 1,000 updates, 23 squares show rosy brown. The white outline marks the upper right square.]) <stages>

At first a single book influences much of the grid. Many samples approach the same few colors. As the neighborhood narrows, the samples spread out again.

*Where does midnight blue go?* To draw a square we find its closest book. To file a book we find its closest square. These two searches need not lead back to each other.

#figure(table(columns:(1fr,auto,auto),align:(left,left,right),inset:4pt,table.hline(),
  table.header([Updates],[Color shown],[Books filed here]),table.hline(),
  ..groups.stages.enumerate().map(((i,row))=>([#(("0","1,000","27,800").at(i))],[#(("Dark magenta","Gray","Midnight blue").at(i))],[#at-corner(row)])).flatten(),table.hline()),
  caption:[*The upper right square in @stages.* The final square is painted midnight blue. Black is the only book filed there. Midnight blue itself finds a closer match one square below.])

== How far does a sample move?

A book selects a square by color. How far a second square follows depends on its distance from the first square on the grid. The two distances play different roles.

Let $x$ be the Oklab color of a randomly chosen book. Each square $u$ has a sample color $w_u$ and a fixed position $g_u$ on the grid. Choose the square $b$ whose sample is nearest to $x$. Each sample moves a fraction of the way toward $x$,

$ w_u' = w_u + alpha h(u,b)(x-w_u). $

The neighborhood function is Gaussian in grid distance, with width $sigma$,

$ h(u,b) = exp(-norm(g_u-g_b)^2/(2 sigma^2)), $

where $alpha$ is the learning rate. Both $alpha$ and $sigma$ decrease during training.

For example, suppose one coordinate of a sample is 0.8. A unit at 0.2 with $alpha h=0.25$ moves to $0.2+0.25(0.8-0.2)=0.35$. Its neighbor at 0.5 with $alpha h=0.1$ moves to 0.53. Both move toward the same sample. Neither can overshoot it, since $w_u'=(1-alpha h)w_u+alpha h x$ is a convex combination when $0<=alpha h<=1$.

= Which squares belong on the same shelf?


In the final grid, 78 squares receive at least one book. We happen to have drawn 78 distinct colors as well. The middle grid shows why these counts need not agree. Its 15 display colors represent 38 occupied squares. To use the final grid for shelving, we still have to decide which squares belong together.

We use a two-stage procedure of the kind studied by Vesanto and Alhoniemi (2000). Our particular rule begins with one region per square and merges only regions that share a grid edge. All squares count equally, including empty ones. We merge the pair that increases the sum of squared distances to region means by the least, stopping at six regions.

*Merge cost.* Let regions $A$ and $B$ contain $a$ and $b$ grid squares. Write $u$ and $v$ for the means of their weight vectors. The increase in the sum of squares is Ward’s criterion,

$ Delta(A,B) = (a b)/(a+b) norm(u-v)^2. $

*Proof.* After merging, both regions use the mean $m=(a u + b v)/(a+b)$. For a weight $x$ in $A$, expand $norm((x-u)+(u-m))^2$. The cross terms sum to zero because the deviations from $u$ sum to zero. The increase from $A$ is therefore $a norm(u-m)^2$. Adding $b norm(v-m)^2$ and substituting for $m$ gives the formula. #h(1fr)$square$

#block(breakable:false)[
  #art(visb(regions(size:if phone {19pt} else {24pt})),[*Six regions of the trained map.* Numbers count books. Letters A–F label the six regions in otherwise empty cells. The top right cell holds black. Just below it, the 3 stands for navy, dark blue and midnight blue. Each cell shows the cover color nearest its learned weight.]) <map-regions>
]

#block(breakable:false)[
  The pale region E at the bottom left of @map-regions contains 39 books. It needs 15 places beyond the end of its shelf. Region F needs eight more.

  #art(visb(case(groups.som.members,size:if phone {5.65pt} else {8.5pt},height:20pt)),[*Two of the six shelves overflow.* The rows follow the letters in the map. Within each row the books run from dark to light. The rule marks the 24th space.])
]

== Grouping the covers directly

*K-means.* Start with six distinct covers as centers. Assign each book to its nearest center. Move each center to the mean of its assigned colors, leaving an empty center where it was. Repeat until assignments stop changing. Of 20 starts (seeds 0 through 19), we kept the smallest sum of squared distances to the centers, from seed #groups.kmeans.seed.

*Complete linkage.* Begin with 139 groups of one. The distance between groups is the largest distance between a member of one and a member of the other. Repeatedly join the two closest groups until six remain. This rule gives black a shelf to itself.

*Ward’s rule on the covers.* Start with individual books and allow any two groups to merge. Use the same increase in the sum of squares as before, with a vote for each book instead of each grid square. This removes the restriction to touching groups as well as the replacement of books by learned colors.

Let $n_j$ be the size of group $j$. To fit the six shelves, we have to move at least
$ E = sum_(j=1)^6 max(0,n_j - 24) $
books out of their assigned groups. We can always move exactly that many if we allow any book to go in any free space. There are five more free spaces than displaced books.

#figure(table(columns:(1fr,auto,auto,auto),align:(left,right,right,right),inset:3pt,table.hline(),
  table.header([Method],[Largest],[Excess],[Kept]),table.hline(),
  ..(("som","SOM regions"),("ward","Ward on covers"),("kmeans","K-means"),("complete","Complete linkage")).map(((k,label))=>{
    let row=groups.at(k)
    ([#label],[#calc.max(..row.sizes)],[#row.overflow],[#row.kept])
  }).flatten(),table.hline()),
  caption:[*Six groups without a capacity limit.* Kept counts books grouped with their closest match before any overflow is moved. Largest is the number of books in the biggest group.])

K-means puts light blue with pink. The map separates them. Direct Ward clustering keeps 136 matches against 126 for the map. It also overflows by two fewer books. On these two counts we have no reason to prefer the map. Its advantage here is that we can inspect how one region meets the next.

== Give the algorithm the shelf length

We asked for six groups without saying when a shelf is full. Change just the assignment step of k-means. Give each of the six centers 24 slots. For each book and each slot, charge the squared Oklab distance to that slot’s center. Find a minimum-cost assignment of 139 books to 144 slots, then recompute the six means. Five slots remain unused, wherever the assignment leaves them.

For fixed centers the assignment is exact. Updating each mean can only lower the cost or keep it unchanged. That doesn’t make the final solution globally optimal. We used the same 20 initial sets of covers as for ordinary k-means and kept the lowest final cost. This is a capacity variant of the assignment approach discussed by #link("https://doi.org/10.3934/aci.2023008")[de Maeyer, Sieranoja and Fränti (2023)].

#art(visb(case(groups.capacity.members,slots:24,size:if phone {9pt} else {13pt},height:19pt)),
  [*With a limit of 24, the groups fit.* The last row has room for four more books. Within each shelf the books run from dark to light.])

The sum of squared distances rises from 1.861 to 2.052. Only 123 books keep their closest match. We know a packing that keeps 139, so those 16 separations are a consequence of the scoring rule and the particular search. The bookcase didn’t force them.

= How much of the map could we shuffle?

A color chart might also help a reader who remembers a shade and wants to find its closest sample. We could shuffle our chart before handing it over. Every sample would still be available. What, precisely, would the reader lose?

#let frames=json("/book/assets/mapframes.json")
#let panel(n)=grid(columns:(4pt,)*20,gutter:0pt,..frames.at(str(n)).hex.map(c=>rect(fill:rgb(c),width:4pt,height:4pt,stroke:none)))
#block(breakable:false)[
  #art(visb(grid(columns:(80pt,)*3,gutter:8pt,align:center,panel(0),panel(100),panel(20000),[Start],[100 steps],[20,000])),
  [*A separate test with 1,000 random sRGB colors.* The grid has 20 rows of 20 squares. Each square shows its current color. After 100 updates a broad neighborhood has drawn many squares toward the same few colors.])
]

For samples $x_1, dots, x_N$, quantization error is the mean distance to the closest unit weight,

$ Q = 1/N sum_(i=1)^N norm(x_i-w_(b(i))). $

It measures how well the available representatives cover the samples. It ignores where those representatives sit on the grid. Permuting all unit weights leaves $Q$ unchanged, because the set of candidate representatives stays the same.

Topographic error instead counts the fraction of samples whose two closest units fail to share a grid edge. Diagonal contact does not count here. #link("https://doi.org/10.1109/ICNN.1996.548907")[Kiviluoto (1996)] gives this topology-preservation measure. Permuting the units can change this error while leaving quantization error untouched.

Put weights 0, 1, and 10 on a line of three units, and query the value 0.4. Its two closest weights are 0 and 1, which share an edge. Reorder the same weights as 0, 10, 1. The nearest distance remains 0.4, but the two nearest weights now occupy nonadjacent units. The query's topographic error changes from zero to one.

Rotating the square grid by a quarter turn preserves both distances and adjacency. Shuffling the same colors preserves the set of distances to a query but can change which cells touch. For a fixed pair of distinct units, a uniform shuffle of the grid gives each pair of positions the same chance. There are $2 times 20 times 19=760$ shared edges among $400 times 399 div 2 = 79,800$ pairs. The chance of sharing an edge is $1/105$. Every best match keeps exactly the same color distance.

On the 1,000 training colors, the final grid has mean matching distance 0.083 and topographic error 0.091. What changes if we ask for colors it has never seen?

#figure(table(columns:(1fr,auto,auto),inset:4pt,table.hline(),
  table.header([Updates],[Mean distance],[Adjacent pairs]),table.hline(),
  [0],[0.084],[9],
  [100],[0.341],[983],
  [20,000],[0.092],[879],table.hline()),
  caption:[*The same 1,000 fresh colors at each stage.* The last column counts queries whose two closest squares share an edge. Seeds 0, 1 and 2 supplied training colors, initial weights and test colors.])

The random grid gives slightly closer matches than the final grid in this run. The grid at 100 steps has the most adjacent pairs, even when both are poor matches. A reader checking the edge neighbors of the closest square would find the runner-up 983 times at that stage and 879 times at the end. This comparison assumes the starting square is known.

= Can a flat map preserve the distances? <projection>

Suppose we leave the books in alphabetical order and put a color index on the end of the bookcase. Each dot in the index represents one book. A reader could use the distance between two dots to judge how different the covers are. Or a reader could start at a familiar cover and look for its closest match. Does a map that does the first job well also do the second?

*Orthogonal projection.* Imagine viewing the cloud of colors from one direction. Two colors on the same line of sight coincide on the page. A pair perpendicular to the viewing direction keeps its full separation. Let $u$ be a unit normal to the projection plane. For two colors with difference vector $v$ in Oklab, their projected separation is

$ d_u = norm(v - (u dot v) u) = sqrt(norm(v)^2 - (u dot v)^2). $

Each direction specifies a plane. We can ask for numerical agreement of distances, or just whether a short distance on the page predicts a short distance in the bookcase. In each case we use all $139 times 138 div 2 = 9,591$ unordered pairs, each with equal weight.

*Agreement of distances.* Pearson’s correlation $r$ compares the two lists of lengths. A value of 1 means that one list is a positive rescaling of the other plus a constant. It does not imply that a value such as 0.97 means 97% of the nearest matches survived.

== Can every pair give the wrong answer?

A simpler index records only whether two books touch. Take the four spines from @opening and call them A, B, C and D from left to right on the first shelf. Can we rearrange them so that every touching pair separates and every separated pair touches?

#let abcd=("powderblue","slateblue","slategray","sienna")
#let little(order)=grid(columns:(1fr,)*4,gutter:1pt,align:center,
  ..order.map(k=>rect(width:100%,height:36pt,stroke:none,fill:rgb(by-name.at(abcd.at(k))))),
  ..order.map(k=>text(size:10pt,"ABCD".at(k))))
#art(visb(grid(columns:if phone {(112pt,112pt)} else {(155pt,155pt)},gutter:20pt,
  little((0,1,2,3)),little((2,0,3,1)))),
  [*Every pair changes status.* The first shelf joins AB, BC and CD. The second joins AC, AD and BD. These are all six pairs.])

With five or more books, the first, third and fifth are pairwise separated. Reversing every answer would make all three touch one another. A straight shelf has no such triple. Four is the largest possible example.

*If we drop the shelf restriction.* Mark each pair of books near or far in any way we like. How many books force three that are all near or all far from one another? Five no longer suffice. Arrange five points on a pentagon, mark the sides near and the diagonals far.

#let cycle5(step)=block(width:110pt,height:94pt,{
  let points=((55pt,8pt),(96pt,38pt),(80pt,85pt),(30pt,85pt),(14pt,38pt))
  for i in range(5) {
    let (x,y)=points.at(i)
    let (u,v)=points.at(calc.rem(i+step,5))
    place(left+top,dx:x,dy:y,line(end:(u - x,v - y),stroke:.9pt+rgb("#394758")))
  }
  for (i,(x,y)) in points.enumerate() {
    place(left+top,dx:x - 7pt,dy:y - 7pt,
      circle(radius:7pt,inset:0pt,fill:white,stroke:.65pt+black,align(center+horizon,text(size:9pt,"ABCDE".at(i)))))
  }
})
#art(visb(grid(columns:(110pt,110pt),gutter:18pt,align:center,cycle5(1),cycle5(2),[Near pairs],[Far pairs])),
  [*Five books without a uniform triple.* Each panel is a cycle through the same five points. The crossings on the right are not vertices. Together the cycles use all ten pairs exactly once.])

Six suffice. Fix one book. At least three of its five pairs have the same mark, say near. If any two of those three are near, they form a near triangle with the fixed book. Otherwise the three form a far triangle. Interchanging the marks gives the other case. This is the #link("https://ximera.osu.edu/math/combinatorics/combinatoricsBook/combinatoricsBook/combinatorics/ramseyTheory/ramseyTheory")[Ramsey number] $R(3,3)=6$. The shelf forced a triple one book sooner.

== What does a distance band tell us? <bands>

Return to the two four-book shelves. Pick a pair uniformly. It has an even chance of touching on the first shelf. Once we know the answer for the second shelf we know the first answer exactly, by reversing it. A completely wrong index can convey a full bit of information.

For a map of 139 books we use four distance bands. How much does a pair’s band on the page tell us about its band in Oklab?

#link("https://doi.org/10.1002/0471200611.ch2")[*Mutual information.*] Divide each list separately into four bands at its quartiles. Keep ties together. Pick a pair uniformly at random. Let $p_(i j)$ be the fraction of pairs in original band $i$ and projected band $j$, and $p_i$ and $q_j$ the respective marginal fractions. In bits, the score is

$ I = sum_(i,j: p_(i j)>0) p_(i j) log_2 (p_(i j)/(p_i q_j)). $

With four equally likely bands, two bits identify the band exactly. Independent bands give zero bits. Relabeling the bands leaves this score unchanged. We therefore also count pairs that fall in the same band in both lists.

*Evolutionary search.* The initial population consists of the leading plane from principal component analysis (PCA) and 23 planes with uniformly sampled normal directions. Each generation retains the four highest scoring planes. Each retained normal produces five variants by independent Gaussian perturbations of its three coordinates followed by normalization. The standard deviation starts at 0.5 and shrinks by a factor of 0.72 at each round. After 20 rounds, take the best view. We repeated the search for each score with seeds 0 through 4. These are the best views found. We have no proof of a global maximum.

== Reading the comparison

For a lookup, pick a book and find its closest *other* cover in three-dimensional Oklab. Keep that answer fixed. On the map, list the other 138 dots in order of increasing distance from the book. Record the position of the answer. An exact hit means position 1. A hit within five means any position from 1 through 5, including 1.

#let results = views.maps
#let choices=(("pca","PCA"),("pearson","Maximize correlation"),("bits","Maximize information"),("tsne","t-SNE"))
#let decimal3(x)={
  let parts=(str(calc.round(x,digits:3))+".").split(".")
  parts.first()+"."+(parts.at(1)+"000").slice(0,3)
}
#block(breakable:false)[
  #if phone [
    #figure(table(columns:(1fr,auto,auto),align:(left,right,right),inset:3pt,
      table.hline(),table.header([9,591 pairs],[Pearson $r$],[Info. (bits)]),table.hline(),
      ..choices.map(((k,name))=>([#name],[#decimal3(results.at(k).pearson)],[#decimal3(results.at(k).bits)])).flatten(),table.hline()),caption:[*Agreement across all pairs.* Correlation measures linear agreement. Information measures how much one distance band tells us about the other.])
    #figure(table(columns:(1fr,auto,auto),align:(left,right,right),inset:3pt,
      table.hline(),table.header([139 lookups],[Exact hits],[Within five]),table.hline(),
      ..choices.map(((k,name))=>([#name],[#results.at(k).first],[#results.at(k).top_five])).flatten(),table.hline()),caption:[*Finding the closest Oklab match.* The last column counts matches among the five closest map points, including exact hits.])
  ] else [
    #figure(table(columns:(1fr,auto,auto,auto,auto),align:(left,right,right,right,right),inset:(x:5pt,y:4pt),
      table.hline(),table.header([],table.cell(colspan:2,align:center)[*9,591 color pairs*],
        table.cell(colspan:2,align:center)[*139 book lookups*],table.hline(start:1),
        [Map],[Pearson $r$],[Info. (bits)],[Exact hits],[Within five]),
      table.hline(),
      ..choices.map(((k,name))=>{
        let row=results.at(k)
        ([#name],[#decimal3(row.pearson)],[#decimal3(row.bits)],[#row.first],[#row.top_five])
      }).flatten(),table.hline()),
      caption:[*Preserving distances and finding a book.* The middle pair of columns measures agreement across all pairs. The last two count successful lookups. The last column includes the exact hits.])
  ]

  *PCA, read across.* The pair distances have correlation 0.968. Knowing a pair’s band on the map removes 1.159 bits of uncertainty about its original band, out of almost two. Of the 139 original matches, 43 come first on the map, 84 more come second through fifth, and 12 fall outside the first five.
]

If we want pair distances to track one another, the correlation search wins among these four maps. If a reader checks only the nearest dot, t-SNE gets 90 answers right, more than twice the 39 obtained by the correlation search. What happened to the other 100 books in the high-correlation view?

#block(breakable:false)[
  #art(visb(plot("pearson",marks:("yellow","greenyellow"),width:if phone {252pt} else {344pt},
      labels:(("yellow","A",10pt,6pt),("lightcyan","B",18pt,-11pt),("greenyellow","C",16pt,11pt)))),
    [*The projection selected for correlation.* A is yellow. B marks a tight group including light cyan and honeydew. C is green yellow.])
  #figure(table(columns:(1fr,auto,auto),align:(left,right,right),inset:3pt,table.hline(),
    table.header([From yellow],[Original],[Projected]),table.hline(),
    [Light cyan],[0.21192],[0.07497],
    [Honeydew],[0.19182],[0.07505],
    [Green yellow],[0.09803],[0.09728],table.hline()),caption:[*Distances from yellow.* Both columns use Oklab units before scaling the drawing. Light cyan and honeydew approach yellow in projection. Green yellow hardly moves closer.])
  Green yellow ranks first in Oklab and fourteenth in the projection. Light cyan edges out honeydew by less than the width of a printed dot.
]

The correlation search improved on PCA by less than 0.005 and lost four first choices. Across the five information searches the number of first choices ranged from 36 to 44. In the best view by information, 7,808 of 9,591 pairs stayed in the same band. Unlike the four-book example, most pairs kept their original classification.

#block(breakable:false)[
  *Allowing the points to move separately.* Our fourth map uses the #link("https://jmlr.org/papers/v9/vandermaaten08a.html")[t-SNE] calculation with a PCA start and Gaussian affinities of perplexity 30. It gives close pairs more weight, adapting the distance scale to each color. The family of maps and the objective both change, so we cannot isolate which change caused the difference.

  #art(visb(plot("tsne",marks:("plum","thistle","violet"),width:if phone {252pt} else {344pt},
     labels:(("plum","P",2pt,-21pt),("thistle","T",1pt,-18pt),("violet","V",-21pt,-14pt)))),
     [*The t-SNE map.* From plum (P) the nearest dot is violet (V). Thistle (T), the actual closest color, ranks 46th.])
  #art(visb(block(width:if phone {222pt} else {282pt})[#spines(("plum","thistle","violet"),h:25pt)]),[*Plum, thistle and violet.* The last two are 0.08111 and 0.08124 from plum in Oklab. The index misses the right book by 45 places but offers a substitute just 0.00013 farther away in color.])
]

== Would a different map help?

If we asked for thistle, returning violet was a mistake. Is that mistake peculiar to this map? We kept the 139 inputs and the lookup test fixed and computed three more kinds of index.

#link("https://arxiv.org/abs/1802.03426")[UMAP] builds a weighted neighborhood graph. #link("https://www.jmlr.org/papers/v22/20-1061.html")[PaCMAP] treats neighbors, moderately close pairs and distant pairs differently as optimization proceeds. #link("https://doi.org/10.1609/aaai.v39i20.35436")[LocalMAP] modifies the neighborhood graph during optimization. These procedures allow individual points to move. They need not preserve distances between groups.

#let recent=json("results/projection-scores.json")
#let span(rows,key)={
  let values=rows.map(row=>row.at(key))
  [#calc.min(..values)–#calc.max(..values)]
}
#figure(table(columns:(1fr,auto,auto,auto),align:(left,right,right,right),inset:3pt,
  table.hline(),table.header([Map],[Exact hits],[Within five],[Thistle rank]),table.hline(),
  ..recent.pairs().map(((name,rows))=>([#name],span(rows,"first"),span(rows,"top_five"),span(rows,"thistle_rank_from_plum"))).flatten(),
  table.hline()),caption:[*Ranges over five runs per method.* Each run uses 139 lookups. Lower rank is better for the single query starting at plum.])

For UMAP, thistle was the first answer in four runs and the second in one. On our t-SNE map it came 46th, even though that map gave more exact hits overall than any of these runs. A good score for the full index gives little protection for one particular query.

We used seeds 0 through 4, ten neighbors and a PCA start for each method. UMAP used minimum distance 0.1. PaCMAP and LocalMAP used their package defaults for the other settings. We used one thread. The earlier t-SNE map has perplexity 30 and a fixed start. These are examples at stated settings, not a comparison of the best attainable scores or of performance on unseen colors.

= Change the ruler, then optimize again

We have treated thistle as the right answer for plum because Oklab ranks it first. What if we had used the formula that gave black a different neighbor in @three? Keep the first two shelves fixed and compare them under each formula. Only the third row optimizes for the new formula.

#figure(table(columns: (1fr, auto, auto), stroke: none, inset: 5pt,
 table.hline(), table.header([Ordering], [Oklab sum], [CIEDE2000 sum]), table.hline(),
 ..("shortest", "greedy + 2-opt", "CIEDE2000 shortest").map(k => ([#k], [#num(comparison.orders.at(k).Oklab.total)], [#num(comparison.orders.at(k).CIEDE2000.total)])).flatten(), table.hline()),caption:[*Three orders of the same 139 books.* The first row minimizes Oklab distance, the last minimizes CIEDE2000. The middle row starts with a greedy order and reverses segments to shorten it in Oklab.])

Under CIEDE2000 the greedy order with local improvements has a smaller total than the optimal Oklab order. Computing a new optimum for CIEDE2000 reduces the total further, but increases the Oklab cost.

Under CIEDE2000, black’s nearest neighbor becomes dark slate gray at approximately 24.308141. The new minimum-total shelf contains no larger step. The same lower-bound proof therefore certifies its bottleneck optimality as well. On this dataset the tradeoff disappears.

Our #link("https://github.com/arclabs561/games/blob/main/maps/results/shelf-distance.md")[CIEDE2000 calculation] agrees with all 34 published test cases to within 0.00005 in both argument orders. Which shelf people prefer remains unmeasured.

CIEDE2000 corrects differences in CIELAB lightness, chroma, and hue with terms that depend on the particular pair. This study uses D65 throughout the conversion and sets its three viewing factors to one. CSS’s `lab()` coordinates use D50 after chromatic adaptation. Substituting those coordinates would change the experiment.

= Which shelf would a reader choose?

Choosing the prettier shelf and identifying the most abrupt adjacent pair are distinct tasks. For either, specify the display or printed materials, lighting, background, viewing distance and color-vision criteria for observers.

The comparison should separate formulas from optimizers. Show the Oklab optimum, the CIEDE2000 optimum, and a declared baseline under the same presentation conditions. Randomize left-to-right reversal and presentation order. Record uncertainty over observers rather than treating repeated judgments from one observer as independent people. The computations here include no preference data.

For a closer comparison, put the shelf that separates black from maroon in @cost beside the learned line in @line-stages. They share the same worst jump. Can people still pick out the one with the smaller total?

Return to the four books in @opening. With the end books fixed, if a reader puts the two blues together, the arrangement minimizes total change. If the reader separates them, it minimizes the greatest change. Even here a choice of shelf alone cannot tell us which colors the reader saw as closest.

= Evidence and reproduction <checks>

*Packing.* Run `uv run python -m maps.repack` for the two searches and `uv run python -m maps.packing_bound` for the exact check. The #link("https://github.com/arclabs561/games/blob/main/maps/results/packing-bound.json")[certificate] lists the 40 forest edges and the six shelves by group number. The tests independently count the requests and compare the enumeration with direct assignments on small graphs.

Each search starts from the original packing, with seeds 0 through 9. Each run proposes 120,000 moves in four cycles of 30,000. The temperature starts at 2 for second choices and 5 for five choices, and falls geometrically toward 2% of its initial value in each cycle. The proposal chooses a group uniformly, then chooses among all 42 groups and one transfer option. A transfer picks a shelf uniformly. Proposals on the same shelf count against the budget.

*The learned line.* The 139 samples start along the first principal axis of the Oklab points. Over 27,800 updates the neighborhood width falls from 34.75 to 0.5 spacings. We sort books by their best unit. Within a unit we sort by distance to the preceding unit minus distance to the following unit, using the endpoint itself for a missing neighbor. Input order breaks residual ties. The 20 trials use seeds 0 through 19. The code for #link("https://github.com/arclabs561/games/blob/main/maps/shelf.py")[the line] uses the same initialization each time.

The photographic study uses #link("https://huggingface.co/datasets/amih/seferehov-spines/tree/b064030c99cd90df2f25adfa9a8c2c9f06342076")[Seferehov spines, version 2]. We initialize the three pixel clusters with the sample nearest the mean, then twice take the sample farthest from its nearest chosen center. We alternate assignment and averaging until the assignments stop changing. A tie goes to the first center. The stored values retain nine decimal places. Run `uv run python -m maps.spines` to recompute the comparisons from the saved summaries.

*Transport.* Run `uv run python -m maps.transport` to score the 53,062 distinct pairs in the draws. A feasible allocation has three row sums and three column sums fixed by the pixel counts. A cycle of positive allocations permits alternating additions and subtractions around the cycle. Choose the direction that does not increase cost and continue until one entry vanishes. Thus some minimum uses a forest. Adding zero edges extends it to a spanning tree. The #link("https://github.com/arclabs561/games/blob/main/maps/transport.py")[calculation] checks all 81 spanning trees on the two sets of three centers. We check the implementation against #link("https://github.com/arclabs561/games/blob/main/tests/test_maps_transport.py")[190 linear programs].

Run `uv run python -m maps.quartets` to enumerate the four-color subsets. For each subset the program checks all twelve paths up to reversal. Tests independently score all 24 permutations on small sets with ties and check the two extreme examples.

*The minimum-total solver.* To minimize the total we add one dummy book with zero distance to every cover and require two incident edges at each book. This may produce several cycles. Whenever a proper subset forms a cycle, we add a constraint requiring at least two edges to leave that subset and solve again. Once there is a single cycle, removing the dummy book gives a path with free ends. Conversely every shelf extends to such a cycle at no extra cost. Thus no cheaper shelf was excluded. The reported minimum relies on the solver’s floating-point arithmetic.

Run `uv run python -m maps.sections` to reproduce the #link("https://github.com/arclabs561/games/blob/main/maps/results/sections.json")[six groups]. The map uses seed 0, starts on the first two principal axes, and trains for 27,800 steps. We break tied choices by the first available index. Run `uv run python -m maps.dividers` after rebuilding the nearest choices to recover the #link("https://github.com/arclabs561/games/blob/main/maps/results/dividers.json")[six rows of books]. An independent check enumerates distributions of the five gaps and verifies every book against its assigned shelf.

Run `uv run python -m maps.neighbors` for the #link("https://github.com/arclabs561/games/blob/main/maps/results/neighbors.json")[choices and shelves]. The program maximizes the retained points by solving each tree twice, once with a place reserved for its parent and once without. The five omitted requests give a separate check. Run `uv run python -m maps.views` for the #link("https://github.com/arclabs561/games/blob/main/maps/results/views.json")[viewing directions, scores and ranks]. The tests recompute the distances from the saved coordinates.

The #link("https://github.com/arclabs561/games/blob/main/tests/test_maps_curiosities.py")[shelf test] reruns both Oklab optimizations and checks each jump. See the #link("https://github.com/arclabs561/games/blob/main/maps/results/maps.json")[map scores] and #link("https://github.com/arclabs561/games/blob/main/maps/results/shelf-distance.json")[distance comparison].

The #link("https://github.com/arclabs561/games/blob/main/maps/shelf.ipynb")[shelf notebook] compares seven methods. We check small shelves by brute force. The #link("https://github.com/arclabs561/games/blob/main/maps/som.py")[SOM code] specifies initialization, schedules, neighbors and ties.

The optional projection replay uses `uv run --python 3.12 --locked maps/project_colors.py` followed by `uv run python -m maps.views`. We saved all 15 sets of coordinates. PaCMAP and LocalMAP use pacmap 0.9.1. UMAP uses umap-learn 0.6.1. Independent tests recompute neighbor ranks from the coordinates.

= Further reading

#link("https://franknielsen.github.io/IG/index.html")[Frank Nielsen’s guide to information geometry] leads to two related questions. When does a nearest point have to be unique? See his #link("https://www.ams.org/journals/notices/201803/rnoti-p321.pdf")[introduction to projections]. What happens when we hold the reference point fixed and change the distance? #link("https://doi.org/10.1007/978-3-030-02520-5_11")[Nielsen and Sun, Figure 9], draw the resulting contours for histograms. Our indigo comparison asks the same question on a finite palette.

#link("https://doi.org/10.3724/sp.j.1089.2024.19879")[Xiao, Xu and Zeng (2024)] study how to order a palette for visual comparison. Their distinction between overall order and continuity between adjacent colors also arises on the shelf.

#link("https://doi.org/10.1016/j.cor.2021.105362")[Lai and colleagues (2021)] study different ways of moving between feasible clusterings. #link("https://doi.org/10.1016/j.cor.2026.107389")[Lu and colleagues (2026)] reduce a partitioning problem before local search. Our reduction to 42 groups follows from the compulsory first choices. Our search uses annealing.

#link("https://doi.org/10.1080/01621459.1963.10500845")[Joe H. Ward, Jr. (1963). _Hierarchical Grouping to Optimize an Objective Function._] Journal of the American Statistical Association 58, 236–244. The additional restriction to adjacent regions is our choice.

#link("https://doi.org/10.1109/72.846731")[Juha Vesanto and Esa Alhoniemi (2000). _Clustering of the Self-Organizing Map._] IEEE Transactions on Neural Networks 11, 586–600. They distinguish learning the prototypes from grouping them.

#link("https://doi.org/10.1109/TIT.1982.1056489")[Stuart P. Lloyd (1982). _Least Squares Quantization in PCM._] IEEE Transactions on Information Theory 28, 129–137. The assignment and mean updates underlie the direct comparison.

#link("https://distill.pub/2016/misread-tsne/")[Martin Wattenberg, Fernanda Viégas and Ian Johnson (2016). _How to Use t-SNE Effectively._] Distill. Their examples show how easily one can misread distances between groups.
