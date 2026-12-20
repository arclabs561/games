#import "/tools/study.typ": study
#import "/tools/editions.typ": phone, fitw, visb, vis
#show: study.with(title: "What makes a color map good?", game: "Maps")
#let data = json("results/maps.json")
#let comparison = json("results/shelf-distance.json")
#let num(x) = str(calc.round(x, digits: 3))
#let css = data.css
#assert(css.at("1D SOM").max_jump < css.shortest.max_jump)
#assert(comparison.orders.shortest.CIEDE2000.total > comparison.orders.at("greedy + 2-opt").CIEDE2000.total)

Where do the gray books go? Sorting by hue puts them beside red, because a computer must give even an undefined hue a value. Would you accept a little more color change along the whole shelf to avoid one abrupt jump?

For the 139 distinct CSS named colors, the shortest shelf in Oklab has a larger worst jump than a shelf learned by a self-organizing map. Black alone proves that the latter's worst jump is optimal. Change the color-difference formula and even the preferred neighbor of black changes. Neither optimization is a measurement of human preference.

= A color is not an appearance

Which small square looks lighter? Cover the backgrounds and compare again.

#visb[
#grid(columns: (1fr, 1fr), gutter: 0pt,
  rect(width: 100%, height: 85pt, fill: rgb("171717"), stroke: none,
    align(center + horizon, rect(width: 36pt, height: 36pt, fill: rgb("888888"), stroke: none))),
  rect(width: 100%, height: 85pt, fill: rgb("f1f1f1"), stroke: none,
    align(center + horizon, rect(width: 36pt, height: 36pt, fill: rgb("888888"), stroke: none))))
]

Both central squares use sRGB #raw("#888888"). The dark surround can make its square appear brighter. This illustration of simultaneous brightness contrast is not a preference experiment, and the strength of the effect can vary with display and viewing conditions. #link("https://doi.org/10.1016/j.visres.2020.04.012")[Sinha and colleagues (2020)] study brightness perception.

A pairwise color difference assigns a number to two color specifications. It cannot, by itself, account for every surrounding arrangement. This limitation matters on a shelf. Moving one cover changes its neighbors, which may change its appearance even though its recorded coordinates stay fixed.

There is a second distinction inside the coordinates. The values sent to an sRGB display are nonlinear encodings of light. A channel value halfway between zero and one is not half the light of white. For a neutral linear-light intensity $Y$, the sRGB encoding above its low-intensity branch is

$ s = 1.055 Y^(1/2.4) - 0.055. $

Thus half the luminance of white gives $s approx 0.735$, or an eight-bit gray near 188. Oklab lightness on the neutral axis is approximately $L = Y^(1/3)$. Half Oklab lightness instead gives $Y = (1/2)^3 = 1/8$, and sRGB near 99. The grays #raw("#BCBCBC") and #raw("#636363") answer different halfway questions. Small departures from the exact neutral-axis identity arise from rounded conversion coefficients.

#let encode(y) = 1.055 * calc.pow(y, 1 / 2.4) - 0.055
#assert(calc.round(255 * encode(0.5)) == 188)
#assert(calc.round(255 * encode(0.125)) == 99)

#link("https://bottosson.github.io/posts/oklab/")[Björn Ottosson's Oklab definition (2020)] supplies the coordinate transform. Its three coordinates describe lightness and two approximately opponent color directions. The shelf study uses Euclidean distance in these coordinates. This is a useful model of color difference, with no claim that equal steps are perceptually identical for every observer or context.

= Three books settle a disagreement

Take black, midnight blue, and dark slate gray. Every shelf containing these three books uses two of their three pairs. Reversing a shelf changes neither total. There are therefore only three distinct totals to compare.

#table(columns: (1fr, auto, auto), stroke: none, inset: 5pt,
 table.hline(), table.header([Pair], [Oklab], [CIEDE2000]), table.hline(),
 [Black–midnight blue], [0.322], [27.325],
 [Black–dark slate gray], [0.405], [24.308],
 [Midnight blue–dark slate gray], [0.181], [27.230], table.hline())

*Proposition.* For three objects with symmetric pair costs, a minimum-total shelf omits a most expensive pair.

*Proof.* Let the three costs be $a$, $b$, and $c$. The three possible totals are $a+b$, $a+c$, and $b+c$. Each equals $a+b+c$ minus the omitted cost. Subtracting the largest cost leaves the smallest total. This argument needs no triangle inequality. #h(1fr)$square$

In Oklab, omit black–dark slate gray. The order black–midnight blue–dark slate gray totals about $0.322+0.181=0.503$. In CIEDE2000, omit black–midnight blue. The order black–dark slate gray–midnight blue totals about $24.308+27.230=51.538$. Rounded terms need not sum to the rounded full-precision result.

The two columns have different units. Their absolute magnitudes cannot be compared. Their ordering of the three pairs can be compared, and it reverses. No positive constant multiplying every Oklab distance could cause that reversal.

CIEDE2000 corrects differences in CIELAB lightness, chroma, and hue with terms that depend on the particular pair. This study uses D65 throughout the conversion and sets its three viewing factors to one. CSS's `lab()` coordinates instead use D50 after chromatic adaptation. Substituting those coordinates would change the stated experiment.

The formula comes from #link("https://doi.org/10.1002/col.20070")[Sharma, Wu, and Dalal (2005)]. It was developed for small industrial color differences. A shelf containing black and saturated colors includes much larger differences. Correctly implementing a formula establishes what it computes, not that it predicts shelf preference.

= A shelf has more than one objective

Let $n >= 2$ distinct colors have a symmetric, nonnegative difference $d(i,j)$. An ordering $pi$ lists each color once. Define its total change $S$ and largest change $B$ by

$ S(pi) = sum_(r=1)^(n-1) d(pi_r, pi_(r+1)), $
$ B(pi) = max_(1 <= r < n) d(pi_r, pi_(r+1)). $

The ends are free. The last book is not adjacent to the first. Minimizing $S$ is a shortest Hamiltonian path problem, meaning a shortest path visiting every vertex exactly once. Minimizing $B$ is its bottleneck version. A shelf that sacrifices several modest steps to avoid one abrupt step can win the second problem and lose the first.

For the CSS set, the recorded Oklab scores show exactly this disagreement.

#table(columns: (1fr, auto, auto), stroke: none, inset: 5pt,
 table.hline(), table.header([Ordering], [Total], [Largest]), table.hline(),
 ..("HSV hue", "Hilbert curve", "greedy + 2-opt", "shortest", "1D SOM").map(k => ([#k], [#num(css.at(k).jump)], [#num(css.at(k).max_jump)])).flatten(),
 table.hline())

The SOM row uses seed zero. Its total is about 10% longer than the shortest total. Its largest jump is about 21% smaller. These are computed scores of particular orders, not average performance over arbitrary shelves or seeds.

Can a small amount of inspection prove any of these orders optimal? For the bottleneck objective, yes.

*Proposition.* Write $m_i = min_(j != i) d(i,j)$ for the distance from color $i$ to its nearest other color. Every shelf satisfies

$ B(pi) >= max_i m_i. $

*Proof.* Every book has at least one neighbor, including a book at an end. An edge incident to book $i$ costs at least $m_i$. The largest edge on the shelf is at least that incident cost. This holds for every $i$, so it holds for their maximum. #h(1fr)$square$

Black's nearest other CSS color in Oklab is midnight blue, at approximately 0.321933. Every shelf therefore contains a jump at least that large. The saved SOM order puts black beside midnight blue at an end, and no other jump exceeds that value. A feasible order meets a universal lower bound, proving that order bottleneck-optimal for this color set and this difference formula. The proof certifies the output of the learning algorithm. It does not certify all future outputs of the algorithm.

The shortest-total shelf has a largest jump near 0.407174. Its optimality for total relies on the integer program and its reported zero gap. The simple black-neighbor argument is a different certificate for a different objective.

= Can we split the difference?

Suppose we can tolerate a jump of 0.36. That leaves plenty of room above 0.322. Can we buy back some of the total distance by relaxing the limit?

Here are the first six books on two shelves, starting at the black end. We got the second shelf by forbidding just one pair of neighbors, black and maroon, and minimizing the total again.

#let first = json("/book/assets/shelves.json").at(1)
#let second = json("/book/assets/constrained.json")
#let strip(row) = grid(columns: (1fr,) * 6, gutter: 0pt,
  ..row.palette.slice(0, 6).map(c => rect(width: 100%, height: 28pt, fill: rgb(c), stroke: none)))
#let score(row) = (
  calc.round(row.ds.sum(), digits: 5), calc.round(calc.max(..row.ds), digits: 5))
#assert.eq(score(first), (8.13336, 0.40717))
#assert.eq(score(second), (8.13896, 0.32193))
#block(breakable: false)[
  #visb[#strip(first)]
  *Black, maroon, dark red…* Total 8.13336. Largest jump 0.40717.

  #visb[#strip(second)]
  *Black, midnight blue, navy…* Total 8.13896. Largest jump 0.32193.
]

The second shelf already reaches black’s lower bound. The answer for 0.36 is therefore the same as for 0.33 or 0.40. Relaxing the limit saves us nothing until we can put maroon back beside black.

*Could a third shelf do better?* Take any shelf. If it contains the black–maroon pair, its largest jump is at least as large as the first shelf’s, and the first shelf has the least possible total. If it omits that pair, the second shelf has the least total among all such shelves _and_ the smallest possible largest jump. Either way, one of the two shelves does at least as well on both counts.

These are the two points of the _Pareto frontier_ for these colors in Oklab. Other arrangements might tie them. The argument needs the two minimum totals, which we obtained with HiGHS using floating-point distances and a reported gap of zero. We can check the largest jumps directly from the saved orders.

*Try it.* Charge the total distance plus $w$ times the largest jump. At $w=0$ the first shelf wins. How soon would you switch? The second shelf costs about 0.00560 more and saves 0.08524 on the worst jump, so the tie is at $w approx 0.0657$.

= When the bound falls short

The nearest-neighbor bound need not be attainable. Consider four abstract colors on a line at coordinates 0, 1, 10, and 11, with ordinary absolute distance. Every point has a neighbor at distance one, so the bound is one. Yet any shelf visiting both pairs must cross from $\{0,1\}$ to $\{10,11\}$ at least once. Every such crossing costs at least nine. The order 0, 1, 10, 11 attains nine, so the true bottleneck optimum is nine.

This example suggests a stronger way to look at a proposed threshold $t$. Draw an edge only when two colors differ by at most $t$. A shelf with largest jump at most $t$ exists precisely when this threshold graph has a Hamiltonian path. A disconnected graph cannot have one. Connectivity is necessary but still insufficient. A four-vertex star is connected, yet a path cannot visit its three leaves without revisiting its center.

The black argument succeeds because there is already a complete shelf meeting the lower bound. Looking only at nearest neighbors would not have established existence.

With at least three colors, we can say more about a particular color. Let its second-smallest incident cost be $s_i$. If $s_i>t$, that color cannot be internal in any shelf whose largest jump is at most $t$. Internal books require two distinct neighbors. Such a color must occupy an end. Consequently, if three colors have $s_i>t$, no qualifying shelf exists. This gives a checkable obstruction stronger than examining one nearest neighbor, though it still does not characterize all feasible shelves.

= How a self-organizing map learns an order

A self-organizing map, introduced by #link("https://doi.org/10.1007/BF00337288")[Teuvo Kohonen (1982)], places adjustable vectors on a fixed grid. The grid coordinates and the color coordinates serve different roles. Grid coordinates decide which units influence one another. Color coordinates decide which unit matches a sample.

For a sampled color vector $x$, find a best-matching unit $b$, whose weight vector $w_b$ is nearest to $x$. For every grid unit $u$, update

$ w_u' = w_u + alpha h(u,b)(x-w_u). $

The neighborhood function is Gaussian in grid distance, with width $sigma$,

$ h(u,b) = exp(-norm(g_u-g_b)^2/(2 sigma^2)), $

where $g_u$ is the position of unit $u$ on the grid. The learning rate $alpha$ and width $sigma$ decrease during training. Early broad neighborhoods encourage common motion. Later narrow neighborhoods permit local specialization.

A one-dimensional worked update makes the geometry explicit. Suppose a weight is 0.2, the sample is 0.8, and $alpha h=0.25$. Its new value is $0.2+0.25(0.8-0.2)=0.35$. A neighbor with weight 0.5 and effective rate 0.1 moves to 0.53. The winner and its neighbor both move toward the same sample, by different fractions.

*Invariant.* If $0<=alpha h<=1$, each new weight is a convex combination of its old weight and the sample. Thus, if all initial weights and samples lie in a convex set, all later weights remain in that set.

*Proof.* Rewrite the update as $(1-alpha h)w_u+alpha h x$. Its coefficients are nonnegative and sum to one. The defining property of a convex set places that combination in the set. Apply the same argument at each update. #h(1fr)$square$

This is a stability statement, not a claim of global optimality. It does not say that the grid never folds, that every sample gets its own unit, or that the eventual shelf minimizes total distance. The repository sorts colors by their best unit on a trained line. Colors sharing a unit are ordered by how they lean toward the preceding versus following unit, then by input index. That tie rule is part of the algorithm.

= Matching and organization are different measurements

For samples $x_1, dots, x_N$, quantization error is the mean distance to the closest unit weight,

$ Q = 1/N sum_(i=1)^N norm(x_i-w_(b(i))). $

It measures how well the available representatives cover the samples. It ignores where those representatives sit on the grid. Permuting all unit weights leaves $Q$ unchanged, because the set of candidate representatives stays the same.

Topographic error instead counts the fraction of samples whose two closest units fail to share a grid edge. Diagonal contact does not count here. #link("https://doi.org/10.1109/ICNN.1996.548907")[Kiviluoto (1996)] gives this topology-preservation measure. Permuting the units can change this error while leaving quantization error untouched. That is an exact reason the two scores cannot be interchangeable.

A small example makes the point. Put weights 0, 1, and 10 on a line of three units, and query the value 0.4. Its two closest weights are 0 and 1, which share an edge. Reorder the same weights as 0, 10, 1. The nearest distance remains 0.4, but the two nearest weights now occupy nonadjacent units. The query's topographic error changes from zero to one.

A uniformly constant grid supplies another warning. It can be visually smooth while representing a broad collection of samples badly. Conversely, a shuffled grid can cover color space well while having no useful spatial organization. Neither score measures a viewer's preference or proves that apparent patches in a map are natural clusters.

Training measurements also need a declared population. Error on the colors used to train a map and error on fresh colors answer different questions. The stored random-color SOM result reports quantization error about 0.083 and topographic error about 0.091 for its recorded run. Those figures are not preference scores or a measure of uncertainty across independent training runs.

= Change the ruler, then optimize again

Changing the score while keeping orders fixed is a controlled comparison. Reoptimizing is a second operation. The distinction matters because a shelf designed for one criterion need not remain competitive under another.

#table(columns: (1fr, auto, auto), stroke: none, inset: 5pt,
 table.hline(), table.header([Ordering], [Oklab sum], [CIEDE2000 sum]), table.hline(),
 ..("shortest", "greedy + 2-opt", "CIEDE2000 shortest").map(k => ([#k], [#num(comparison.orders.at(k).Oklab.total)], [#num(comparison.orders.at(k).CIEDE2000.total)])).flatten(), table.hline())

The old Oklab optimum loses to the old greedy order when both are rescored using CIEDE2000. The newly optimized CIEDE2000 order improves the new score further, but makes the Oklab score worse. These are disagreements about the objective, not contradictory claims about the same optimization problem.

Under CIEDE2000, black's nearest neighbor becomes dark slate gray at approximately 24.308141. The new minimum-total shelf contains no larger step. The same lower-bound proof therefore certifies its bottleneck optimality as well. The earlier tension between total and worst step disappears on this dataset under this formula. There is no general theorem that the two objectives must conflict, nor one that they must agree.

= What would settle the perceptual question?

A numerical ordering is reproducible once the colors, conversion, distance, and objective are fixed. Human smoothness judgments require observations. A useful preference study would specify display calibration or printed materials, illumination, surround, viewing distance, color-vision inclusion criteria, and what observers are asked to judge. Choosing the prettier shelf and identifying the most abrupt adjacent pair are distinct tasks.

The comparison should separate formulas from optimizers. Show the Oklab optimum, the CIEDE2000 optimum, and a declared baseline under the same presentation conditions. Randomize left-to-right reversal and presentation order. Record uncertainty over observers rather than treating repeated judgments from one observer as independent people. A disagreement between formulas motivates such a study but supplies none of its results.

For a closer comparison, put the second Oklab shelf beside the SOM shelf. They share the same worst jump. Can people still pick out the one with the smaller total?

*Exercise.* For the four points 0, 1, 10, 11, prove that the minimum total is 11 and the minimum largest step is nine. Then add a fifth point at 5. Determine whether both objectives still admit a common optimum. Hint for checking the total is that a path must connect the smallest coordinate to the largest. For the bottleneck, examine which edge can connect the leftmost pair to the rest.

= Evidence and reproduction

The tables use the #link("https://github.com/arclabs561/games/blob/main/maps/results/maps.json")[map scores] and #link("https://github.com/arclabs561/games/blob/main/maps/results/shelf-distance.json")[distance comparison]. The #link("https://github.com/arclabs561/games/blob/main/tests/test_maps_curiosities.py")[shelf test] reruns both Oklab optimizations and checks the color of every book and the size of every jump.

The #link("https://github.com/arclabs561/games/blob/main/maps/shelf.ipynb")[shelf notebook] compares seven methods. The #link("https://github.com/arclabs561/games/blob/main/maps/som.py")[SOM code] specifies initialization, schedules, neighbors and ties. We check small shelves by brute force. For 139 colors the total optima rely on HiGHS reporting zero gap in floating-point arithmetic.

Our #link("https://github.com/arclabs561/games/blob/main/maps/results/shelf-distance.md")[CIEDE2000 calculation] agrees with all 34 published test cases to within 0.00005 in both argument orders. Which shelf people prefer remains unmeasured.
