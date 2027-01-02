# Maps

How would you sort a bookcase by color? Put powder blue at one end and sienna at the other.
Which goes next to powder blue, slate blue or slate gray? Keeping the blues together gives
the smaller sum of color changes. It also creates the largest jump.

[Paper](https://github.com/arclabs561/games/releases/latest/download/maps.pdf) · [Phone edition](https://github.com/arclabs561/games/releases/latest/download/maps-phone.pdf)

![Twelve books in four orders: by HSV hue, by Oklab hue, along a Hilbert curve through the RGB cube, and the shortest ordering. The number after each label is the total color jump.](figures/shelf.svg)

*Twelve books in four orders. The top two rows sort by hue, putting the four grays at the red end and light pink beside crimson. The third follows a Hilbert curve. The bottom row has the smallest total color jump.*

On a shelf of 139 CSS colors, sorting by hue costs 3.1 times the smallest possible total color change in Oklab. Suppose one jarring jump bothers you more than a lot of small ones. Would you still choose the order with the smallest total?

Look at black. Its nearest neighbor is midnight blue, a distance of 0.322. Every shelf must have at least one jump that large, since black has to stand next to something. The [self-organizing map](figures/css-shelves.svg) puts black at one end, midnight blue next to it, and keeps every other jump at or below 0.322. The order with the smallest total has a jump of 0.407.

## Four books at a time

The [148 CSS names](https://www.w3.org/TR/css-color-4/#named-colors) give 139 distinct colors.
Of their [14,891,626 sets of four](results/quartets.json), 1,015,926 have no order that
minimizes both the sum and the largest step. Run `uv run python -m maps.quartets`
to try all twelve orders per set, counting reversals once.

For printed spines, even the meaning of a book’s color is in doubt.
In [10,000 samples](results/spines.json) of four photographs, the mean color and
the largest color cluster had no shortest order in common 55% of the time.
Using just the center quarter of each photograph reduced that to 48%.
The [transport comparison](results/transport.json) holds the three colors and
their proportions fixed and changes how we match them across spines.

The [Seferehov spines](https://huggingface.co/datasets/amih/seferehov-spines/tree/b064030c99cd90df2f25adfa9a8c2c9f06342076)
are by Ami Heines, [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
We keep summaries for 697 files and four [unchanged examples](data/spines/)
from the training split. Run `uv run python -m maps.spines` to replay the draws.
Pass the dataset root to recompute the summaries from both splits. Then run
`uv run python -m maps.transport`. The files can include background and repeated
views of a book. The intervals in the paper describe sampling within this collection.

## Ordering books by color ([`shelf.ipynb`](shelf.ipynb))

Grays have no hue, and HSV reports 0°, the hue of red. Browns are dark oranges. Pastels share their hue with strong colors. A useful shelf has to account for lightness too. Here a color is a point in Oklab, and a jump is the straight-line distance between adjacent colors. Add the jumps to score the whole shelf.

![Three book covers labeled midnight blue, black and dark slate gray.](figures/three-covers.svg)

*Which book belongs next to black? Oklab picks midnight blue. CIEDE2000 picks dark slate gray. The distance formula changes the answer.*

[Compare all seven orderings of the 139 colors](figures/css-shelves.svg). In the SOM row, black is at the left end and midnight blue is its neighbor. No jump in that ordering exceeds 0.322.

| Order of the 139 colors | Total jump | Largest jump |
|---|---|---|
| Smallest total | 8.133 | 0.407 |
| Self-organizing map, seed 0 | 8.975 | 0.322 |
| Smallest total with black and maroon apart | 8.139 | 0.322 |

The map takes the long way around to get its small worst jump. Can we do better? Forbid black beside maroon and minimize the total again. The [new order](../book/assets/constrained.json) adds only 0.069% to the original minimum and still reaches the lower bound.

Even a limit of 0.40 on the worst jump rules out black beside maroon. So relaxing the limit from 0.33 to 0.40 saves nothing. The [check](../tests/test_maps_curiosities.py) reruns both optimizations with HiGHS and recomputes every jump. The minimum totals rely on floating-point arithmetic.

**What counts as a color jump changes the answer.** On three books, Oklab prefers black–midnightblue–darkslategray. CIEDE2000 prefers black–darkslategray–midnightblue. On all 139 colors, the old Oklab optimum loses to the old greedy ordering under CIEDE2000. Reoptimizing cuts that new score by about 15%. The CIEDE2000 optimum also minimizes the largest step, so the tradeoff between total change and worst step disappears. [The worked comparison](results/shelf-distance.md) gives the scores, the lower-bound proof and the viewing assumptions. Neither formula establishes which shelf a person would prefer.

The [shelf notebook](shelf.ipynb) compares seven methods and shows the three-point example in which one t-SNE step changes A–B–C to C–A–B. For a quick ordering, greedy + 2-opt comes within 2.6% of the shortest total on the 139 colors. It finds the exact shortest path on 91 of 100 random ten-book shelves. The notebook checks each against exhaustive optimization and examines why the choice of step size matters for t-SNE.

## Where is midnight blue?

On the shortest shelf, black is first. Its closest match, midnight blue, is
book 135. If every book gets one point for sitting beside its closest color,
that shelf scores 122 out of 139. The [best possible score](results/neighbors.json)
is **134**. Four books need more than two neighbors each to satisfy everyone.
Slate gray alone has four requests. Run `uv run python -m maps.neighbors` to
rebuild the table of choices and the shelf that meets the bound.

Suppose each book only needs to share a section with its closest match.
We can make [42 sections](results/neighbors.json), one for each pair that
choose each other. If instead we group all books connected by steps below
a common limit, the first limit large enough to give black a neighbor
connects the whole shelf. The order with black and maroon kept apart supplies the path.

## Six shelves of 24 books

Give a book one point if its closest match is on the same shelf. With the
shortest order fixed, the best of [252 cuts](results/dividers.json) scores
132. Rearrange the 42 groups intact and all 139 score. Five shelves hold
23 books each and the sixth holds 24.

Require each book’s two closest matches on the same shelf and 136 books would
have to fit on one shelf. If all first choices are compulsory, the most second
choices we can keep is **127**. A [randomized search](results/repack.json)
found 126. The [exact check](results/packing-bound.json) gives a packing for
127 and excludes 128 by checking 935 ways to cut a forest of links between groups.

We also tried [four clustering methods](results/sections.json). Treating each
cluster as a shelf leaves 23 books beyond the ends for the map regions,
21 for Ward’s method, 22 for k-means and 36 for complete linkage. Enforcing
capacity during k-means makes all the books fit, but separates 16 first choices.

Run `uv run python -m maps.sections` for the groups and `uv run python -m maps.dividers`
for the capacity test. After `maps.neighbors` and `maps.dividers`, run
`uv run python -m maps.repack` and `uv run python -m maps.packing_bound`.

## Looking up a book on a map

On a flat map, how often does a book keep its closest match? We compared
the 9,591 distances between covers with the distances on the map. We tried
turning the three-dimensional cloud of colors to get a better view.
Our [best view by correlation](results/views.json) reached 0.973, yet only
39 covers kept their closest match. A search using mutual information
between distance quartiles kept 44. The saved two-dimensional t-SNE map
kept 90. It lets points move independently and uses a different objective.
Run `uv run python -m maps.views` to replay the searches and score all four
maps, including the principal plane used as a starting point. The same command
checks [five runs each](results/projection-scores.json) of UMAP, PaCMAP and
LocalMAP using saved coordinates. To regenerate the coordinates first, run
`uv run --python 3.12 --locked maps/project_colors.py`.

## What else do the maps keep?

The other studies ask what survives when a map changes the data. Choose one independently of the shelf problem.

- [Random projections](#random-projections-jlipynb) keep distances within a tolerance. Does that keep a Codenames [guesser's choice](#random-projections-and-the-guessers-pick)?
- [SNE and t-SNE](#sne-and-t-sne-sneipynb) put similar Pokémon together. Do they also bring together every similar pair?
- [Self-organizing maps](#self-organizing-maps-somipynb) can put Chansey and Blissey on the same square. How should we score the ties?
- [Neighbor ranks](#t-sne-from-neighbor-ranks-ranktsnepy) and [fewer bits per coordinate](#bits-per-dimension-and-the-guessers-pick-quantizepy) discard different information. The later sections measure what each loses.

## The questions as modeled

- Minimizing the shelf's total jump gives a shortest Hamiltonian path with free ends. The solver adds a dummy book at zero distance from every book and cuts out smaller loops until one loop remains.
- **Neighbor preservation** is scored by Venna and Kaski's trustworthiness T(k) and continuity C(k), which compare each point's k nearest neighbors in the data and on the map. With distinct distances both are 1 for a map that keeps every k-neighborhood. For ties on the map, we average its best and worst scores. For ties in the original data, we average each endpoint over all orders of the equally distant neighbors. This extension makes the score independent of row order. [The derivation and replay](results/ties.md) explain the convention.
- **Distortion** of a random map is the smallest ε with (1 − ε)|u − v|² ≤ |f(u) − f(v)|² ≤ (1 + ε)|u − v|² for every pair: squared distances, as in the lemma's statements.
- **Point sets.** The 139 distinct CSS named colors. The raw base stats of the 721 Pokémon species of Generations 1 to 6, in six dimensions. Some species have the same stats (Charmander and Cyndaquil, for one), so there are 705 distinct points. The 400 Codenames words of `codenames/words.txt` as unit vectors from the wordllama static table, in 256 dimensions.

## Results

The worked sections give the main comparisons. These additional counts come from [results/maps.json](results/maps.json).

<details>
<summary>Other measured results</summary>

| Result | Value | How it is known |
|---|---|---|
| Shortest total jump, 12-book shelf | 1.710; HSV hue sort 3.674 (2.15 times) | exact (Held-Karp), checked by brute force on 9 of the books |
| 139 CSS colors, total jump of other methods | greedy + 2-opt 8.342, 1D SOM 8.975, 1D t-SNE 9.262, Hilbert curve 12.51, HSV hue 24.89, Oklab hue 25.65 | computed (seed 0 for the SOM and t-SNE) |
| Continuity C(5), 139 CSS colors | 1D t-SNE 0.964, 1D SOM 0.948, shortest 0.908, greedy 0.890 | computed |
| 100 random 10-book shelves, mean excess over shortest | greedy + 2-opt 0.1% (solves 91%), 1D SOM 2.5%, 1D t-SNE 22.5% (17.6% to 22.5% over t-SNE seeds 0 to 9), Hilbert 32.7%, hue 57% | exact optimum per shelf; methods computed; shelf seeds 0 to 99 |
| Variance of one pair's ratio, Shuckle and Blissey, k = 16 | ±1 map 0.0764 (formula 0.0768), Gaussian 0.127 (formula 0.125) | simulated, 20,000 maps, standard error 0.0015 or less; formula exact |
| Words, T(10) / C(10) | t-SNE 0.766 / 0.744, SNE 0.677 / 0.787, PCA 0.630 / 0.680 | computed |
| SOM on random colors, 20 × 20 | quantization error 0.083, topographic error 0.091 | computed (seeds 0 and 1) |

</details>

## How the results are checked

The notebooks compare their results with the saved numbers. Tests check shortest shelves against brute force, gradients against finite differences, and the count of changed guesses against every board on small examples.

<details>
<summary>Independent checks and reproducible arithmetic</summary>

- **Shortest orderings.** Held-Karp agrees with brute force on every shelf of 5 to 9 books in the tests, and the integer program gives the same lengths. HiGHS certifies the 139-color minimum with a zero optimality gap.
- **Oklab** reproduces all four rows of Ottosson's published table of test values.
- **The Hilbert index** visits every cell once, by unit steps, in the 8 × 8 square and the 4 × 4 × 4 and 8 × 8 × 8 cubes.
- **Rank scores.** Trustworthiness equals scikit-learn's `trustworthiness` on random data; continuity equals trustworthiness with the two spaces swapped; for a shelf of 8 books, the best and worst tie orders match the extremes found by enumerating every order of the tied books.
- **SNE and t-SNE.** The perplexity search hits its target to 10⁻⁶. All three gradients (SNE, symmetric SNE, t-SNE) match finite differences. P matches scikit-learn's to 10⁻⁶, and the t-SNE cost and gradient match its `_kl_divergence` to 10⁻¹⁴.
- **Random projections.** For Gaussian maps one pair's ratio follows χ²ₖ/k exactly; the notebook compares a histogram of 20,000 maps with that density. The variance formula (2 + (m₄ − 3) Σ aᵢ⁴/|a|⁴)/k is checked by hand on a single coordinate and by simulation on two pairs.
- **kNN affinities** match a loop over their definition, and an increasing change of the distances leaves them unchanged. A Gaussian run given its P directly has the same bits as the folder's t-SNE run, and seed 0 reproduces the saved t-SNE scores. Distance correlation matches Székely, Rizzo and Bakirov's sums on a small case.
- **The guesser's pick.** The counting formula matches every clue and every board on four small sets of 8 to 11 points. On the words, 20,000 random clues with random boards (seed 1) give 87.78% changed, with Wilson interval 87.31% to 88.22%, against the exact 87.74% for the same map. The exact margin distribution matches every board on a small set. The worst distortions of these maps equal the distortion study's, since they are the same maps.
- **Quantizers.** Rounding by hand on one column, and its error stays within half a cell. At 8 bits, RaBitQ's distance estimates are within 0.01 of the exact squared distances. Exact distances in float32 change no picks.
- **Results file.** `python -m maps.study` writes `results/maps.json` and `results/maps.npz`. A test recomputes the quick sections (12-book shelf, projections, SOMs) and compares them with the file. Each notebook's last cell compares the slow sections it computes. Another test redraws every figure from the results and compares the SVG bytes. CI reruns the notebooks and compares their text and figures.
- **Reproducible bits.** SNE and t-SNE magnify last-bit differences. numpy picks a different exp and log for each CPU, and the SVD and matrix products of OpenBLAS differ the same way. Before `portable.py`, the 1D t-SNE's mean excess on the 100 shelves came out anywhere from 18.3% to 21.4%, depending on the machine. `portable.py` now computes these functions and the principal axes from IEEE basic operations, which give the same bits on every machine. The SNE, t-SNE and SOM code writes its matrix products as elementwise sums. A test pins the bits of these functions and of short SNE, t-SNE and SOM runs. Every computation behind the saved results gave the same bits on 20 GitHub runner jobs, which had seven CPU models from AMD, Intel, Apple and Arm, some with AVX-512 and some without. It gave the same bits on a Hugging Face Jobs CPU and on the machine that wrote the results. The random projections still use BLAS; CI reruns them with one BLAS thread.

</details>

## Random projections ([`jl.ipynb`](jl.ipynb))

![Worst distortion of the 400 word vectors against the target dimension k from 4 to 1,024, for Gaussian, ±1 and sparse maps, with the exact union bound and Achlioptas's bound.](figures/jl.svg)

*Median worst distortion of 20 maps for each k, on log scales. The three kinds of map overlap. Both bounds hold with probability at least 1 − 1/n and say nothing below about k = 128.*

For 400 words, Gaussian maps need about 1,000 dimensions before the median worst squared-distance error falls to 20%. The vectors started with only 256 dimensions. The theorem gives a guarantee independent of the starting dimension, which can be a poor bargain for a small dataset. On the six Pokémon stats, PCA keeps every distance using six dimensions.

The [projection notebook](jl.ipynb) derives the bound and compares Gaussian, ±1 and sparse matrices. It also asks why ±1 entries distort the Shuckle–Blissey difference less. Their variance depends on how the difference is spread across coordinates. The [Codenames comparison](#random-projections-and-the-guessers-pick) below tests whether keeping distances approximately also keeps a decision.

## SNE and t-SNE ([`sne.ipynb`](sne.ipynb))

![The Pokémon stat lines mapped by PCA, SNE and t-SNE, colored from light to dark by stat total.](figures/sne-pokemon.svg)

*705 Pokémon stat lines, colored by stat total (light is low). SNE fills a disk evenly, the crowding problem; t-SNE leaves gaps between groups.*

The [notebook](sne.ipynb) builds SNE, symmetric SNE and t-SNE from their probability models, checks the gradients, and tries them on eleven separated clusters. The Student-t tail weakens the attraction between moderately distant points, letting the gaps widen. A visible gap still leaves the question of which neighbors a map lost.

![Trustworthiness against continuity at k = 10 for PCA, SNE, symmetric SNE, t-SNE and a SOM of the Pokémon stats.](figures/tradeoff.svg)

*Each map of the Pokémon stats as one point. Up is continuity (true neighbors kept), right is trustworthiness (shown neighbors true).*

The Gaussian maps are the more continuous and t-SNE the more trustworthy, on the Pokémon and on the words. Venna and Kaski (2006) report the same trade-off, and Venna et al. (2010) explain it: SNE's cost is a smoothed recall. On the Pokémon, take a point's 20 nearest in the data as its true neighbors. t-SNE's nearest point on the map is one of them 98% of the time, against under half for SNE. Retrieving 70 or more points from the map, SNE recovers more of them. scikit-learn's exact t-SNE, with the same settings, reaches a cost of 0.93 against 0.932 here.

## Self-organizing maps ([`som.ipynb`](som.ipynb))

![Kohonen's color demonstration: a 20 by 20 map trained on 1,000 random colors, each unit painted with its weight.](figures/som-colors.svg)

*Kohonen's color map after 20,000 steps. Neighboring units hold similar colors, and the edges hold the strong ones.*

A 16 × 16 map of the Pokémon stats uses 240 of its 256 units, so about three Pokémon share a unit. At k = 10, its favorable and unfavorable trustworthiness scores average to 0.981 and 0.953 over the original distance ties. Their midpoint, 0.967, matches t-SNE (0.966) and is above PCA and SNE. Its continuity, 0.917, is the lowest of the five maps. Venna and Kaski (2001) found the same pattern for SOMs against multidimensional scaling on three other data sets. The notebook shows each stat's component plane and the U-matrix.

## t-SNE from neighbor ranks ([`ranktsne.py`](ranktsne.py))

[Open the comparison of 20 starts for each dataset](figures/ranktsne.svg). Each circle is one random start and each diamond is the PCA start. The horizontal axis scores whether neighbors shown together belong together. The vertical axis scores whether original neighbors stay together. The two groups overlap for Pokémon. For words, the kNN maps sit higher and farther right.

How much do the neighbor distances matter to t-SNE? The Gaussian affinities of perplexity 30 weight a point's near neighbors by distance. The **kNN affinities** of Böhm, Berens and Kobak (2022) give weight 1 to a pair when either point is among the other's 15 nearest, and 0 otherwise. Only ranks enter, so any increasing change of the distances gives the same map. Both go through the same optimizer, from 20 random starts (seeds 0 to 19, the same start for both) and from the **PCA start**: the first two principal components, scaled so the first has the spread of the random start (Kobak and Berens 2019). The PCA start leaves nothing to chance, so it is one run.

<details>
<summary>Scores, neighborhoods and tied distances</summary>

On the Pokémon, the rank-only maps score lower at k = 5, about the same at k = 10, and higher at k = 20:

| Pokémon, 20 seeds | Gaussian | kNN, k = 15 | kNN minus Gaussian |
|---|---|---|---|
| T(5) | 0.9836 | 0.9732 | −0.0105 (−0.0110 to −0.0099) |
| T(10) | 0.9691 | 0.9685 | −0.0006 (−0.0014 to 0.0002) |
| T(20) | 0.9502 | 0.9554 | +0.0052 (0.0044 to 0.0060) |
| C(5) | 0.9646 | 0.9571 | −0.0075 (−0.0079 to −0.0071) |
| C(10) | 0.9512 | 0.9512 | −0.0001 (−0.0006 to 0.0004) |
| C(20) | 0.9362 | 0.9372 | +0.0010 (0.0006 to 0.0014) |

*Means over seeds 0 to 19; the differences are paired by seed, with 95% t intervals.*

- **Smallest neighborhoods.** The kNN affinities keep fewer 5-neighborhoods. A likely reason, not tested here: all 15 neighbors get the same weight, so nothing holds the nearest few closer than the 15th. On the CSS colors the same holds and reaches k = 10: T(10) is 0.009 lower (0.007 to 0.012).
- **Words.** On the 400 word vectors the kNN maps score higher: T(10) by 0.053 (0.048 to 0.057), C(10) by 0.033 (0.028 to 0.038). A likely reason, also not tested: in 256 dimensions the distances bunch together, so a Gaussian of perplexity 30 spreads its weight thinly over many words, while the kNN weights stop at the 15th.
- **Choice of k.** From the PCA start on the Pokémon, k = 10 gives T(10) 0.9719 and C(10) 0.9515, against 0.9697 and 0.9520 for Gaussian t-SNE. k = 45 gives T(10) 0.940. Böhm et al.'s k = 15 is close to the best of k = 5, 10, 15, 30 and 45 here.
- **Ties.** Base stats are integers, and 39 of the 705 stat lines have their 15th and 16th neighbors at the same distance. Training's kNN affinities choose among those ties by index. The evaluation averages over tied original neighbors, so shuffling rows of the same data and map cannot alter the score. Changing which neighbors training includes could still change the map.

</details>

**Layouts.** Böhm et al. describe their MNIST maps as "almost identical" in Figure 4. Here the broad shape can agree while many local neighbors change.

| Similarity of two maps | Pokémon | colors | words |
|---|---|---|---|
| Distance correlation, kNN against Gaussian, PCA start | 0.980 | 0.987 | 0.384 |
| Same, from the same random start (mean of 20) | 0.979 | 0.985 | 0.458 |
| Gaussian against Gaussian from the next seed (mean of 19) | 0.988 | 0.985 | 0.503 |
| Share of 10 nearest on the map in common, kNN against Gaussian, PCA start | 0.585 | 0.755 | 0.239 |
| Same, Gaussian against Gaussian from the next seed (mean of 19) | 0.820 | 0.871 | 0.445 |

On the Pokémon and the colors the two affinities give similar overall layouts by distance correlation, about as close as two random starts of one method. Up close they differ more than a change of seed does: the two maps from the PCA start share 58.5% of each Pokémon's 10 nearest neighbors, against 82.0% for two seeds of Gaussian t-SNE. On the words the layout changes from seed to seed even within one method (distance correlation about 0.5), so there is no stable layout to match. These data are small (139 to 705 points against MNIST's 70,000), and the optimizer is the 2008 paper's, not openTSNE's, so the comparison is in kind only.

![The PCA-start maps of the Pokémon, the CSS colors and the words, with Gaussian affinities above and kNN affinities below.](figures/ranktsne-maps.svg)

*Maps from the PCA start, Gaussian above and kNN below; the Pokémon are shaded by stat total and the colors drawn in their own color. The words fill a disk under both.*

**Seeds and starts.** The seed-0 t-SNE map in the results table, T(10) = 0.966, is the lowest of the 20 seeds; the range is 0.966 to 0.972. The SOM's 0.967 lies inside it. The PCA start falls inside the random starts' range on the Pokémon: it beats 60% of them on T(10). On the colors it gives Gaussian t-SNE a C(5) of 0.986, above all 20 random starts.

**Why the cost has this shape.** Take a point that gives its nearest neighbor p = 0.1 of its probability. If the map shows that neighbor far away, at q = 0.001, the term p log(p/q) adds 0.1 × ln 100 = 0.46 to the cost. Now take a far point with p = 0.001, shown nearby at q = 0.1. Its term is 0.001 × ln 0.01 = −0.005, much smaller in magnitude. The mistake costs only through the other q's, which must shrink to make room, since the q's sum to 1.

<details>
<summary>How the two probability distributions weight a mistake</summary>

In general KL(P‖Q) = Σ p log(p/q) is an average over pairs drawn from P. Pairs that P calls likely are checked, and a small q for one of them costs up to log(1/q), without bound. Pairs that P calls unlikely are rarely drawn, so placing them close is cheap. Venna et al. (2010) read this as recall: KL(P‖Q) punishes true neighbors that the map misses, and the reverse divergence KL(Q‖P) punishes false neighbors, the precision side.

With kNN affinities the asymmetry is total. A pair outside both neighbor lists has p = 0 and no term at all. Such pairs are kept apart only by Q's normalization, which acts as a repulsion between all points (Böhm et al., equation 1). The affinity matrix records which pairs are neighbors, but does not prescribe distances for the other pairs.

</details>

## Random projections and the guesser's pick

Try **bay** as the clue on a board made from the first 25 words in this deck. The word vectors put **ball** just ahead of **bag** (cosines 0.151 and 0.142). Map those same vectors to 256 dimensions with the seed-0 Gaussian projection. Now **bag** edges ahead, 0.226 to 0.225. That counts as one changed pick.

![Share of clue-board pairs whose pick changes, and the worst distortion, against k from 4 to 65,536, for three kinds of random map and for uncentered SVD.](figures/guesses.svg)

*Above, the share of picks changed; below, the median worst distortion of the same 20 maps. The range over 20 maps is narrower than the lines. The dotted lines mark 5% and ε = 0.2.*

The embedding guesser of the Codenames folder ranks a board's 25 words by cosine with the clue and picks the top one. Here a clue is one of the 400 deck words and a board is any 25 of the other 399. After a random map to k dimensions, how often does the pick change? The distortion study bounds distances; this asks about the decision.

For one map, [`guesses.py`](guesses.py) counts the share exactly over all 400 clues and all C(399, 25) boards for each. Fix a clue and a word w. Both guessers pick w exactly when w is on the board and none of the m_w words that beat w in either ranking is. That is C(398 − m_w, 24) of the C(399, 25) boards. We use the same maps as in the distortion study, with seeds 0 to 19 for each kind and k.

At 1,024 dimensions, every squared distance stays within 19% in the median run, yet 31.7% of picks change:

| Dimensions | Picks changed | Distortion ε |
| --- | ---: | ---: |
| 64 | 74.1% | 0.98 |
| 256 | 52.9% | 0.41 |
| 1,024 | 31.7% | 0.19 |
| 4,096 | 17.25% | 0.098 |
| 16,384 | 8.9% | 0.048 |
| 65,536 | 4.5% | 0.025 |

*For 20 Gaussian projections at each size, the middle column gives the mean share of picks changed and the last gives the median worst distortion. Each map's share is exact. Each mean's 95% t interval is under ±0.3 points. The ±1 and sparse projections come within 0.3 points of the Gaussian mean at every size.*

- **Why.** The pick's lead over the runner-up is small. Over all clues and boards, its median is 0.033 in cosine, and 5% of them have a lead under 0.0024 (exact). A random map moves each cosine by noise that shrinks like 1/√k. The share changed then falls like 1/√k: from k = 4,096 on, each fourfold k halves the share.
- **Uncentered SVD** changes 34.1% of picks at k = 64 and 14.7% at k = 128, against 74.1% and 64.1% for a random map. At k = 256 it is a rotation and changes none.

Uncentered SVD retains the original origin. Ordinary PCA centers first: subtracting the mean of these vectors preserves every pairwise distance, yet changes **7.03%** of picks under the same uniform draws of clues and boards. Cosines depend on the origin. A distance guarantee alone therefore cannot certify these decisions; norms relative to the origin and the winning margins matter too.

## Bits per dimension and the guesser's pick ([`quantize.py`](quantize.py))

![Share of picks changed against coordinate bits per word, for random projections to k dimensions and for three quantizers at 1 to 8 bits per dimension.](figures/storage.svg)

*The x-axis counts coordinate bits. Each projection uses k 32-bit coordinates. Each quantizer uses 256 codes of b bits. The dotted line marks 256 float16 coordinates per word.*

How much does rounding the vectors change the pick? The guesser keeps the clue's own vector and ranks the other words by their approximate squared distance to it. For unit vectors that ranking is the cosine ranking. The clues and boards are those above, and the share is again exact for each quantizer. Keeping every exact clue vector would already retain the original word table, so the plot alone does not establish a storage saving.

**Quantizers.**
- **RaBitQ** (Gao and Long 2024 give the 1-bit version), as implemented in qntz, the Rust library with a Python binding at arclabs561/qntz (version 0.1.3 from PyPI). It applies a seeded random rotation, then codes each dimension in b bits. A few correction factors per word let it estimate the distance from an uncoded query.
- **Rounding** splits each dimension into 2^b equal cells between its smallest and largest value over the 400 words, and stores each value as the midpoint of its cell.
- **Rounding after a rotation** applies a seeded random rotation first, to test whether RaBitQ's rotation explains its lead.

Share of picks changed at each bit depth. The last column rounds after rotation.

| Bits | RaBitQ | Rounding | Rotated |
| --- | ---: | ---: | ---: |
| 1 | 44.1% | 47.2% | 47.4% |
| 2 | 25.2% | 36.7% | 36.6% |
| 3 | 13.7% | 20.5% | 20.2% |
| 4 | 8.2% | 10.7% | 10.55% |
| 5 | 4.0% | 5.4% | 5.4% |
| 6 | 2.0% | 2.7% | 2.7% |
| 8 | 0.49% | 0.71% | 0.68% |

*RaBitQ and rotated rounding report means over seeds 0 to 9. Each seed's share is exact. Each mean's 95% t interval is within ±0.3 points.*

- **RaBitQ leads at every bit count**, by 2.5 to 11.5 points from 1 to 4 bits. Rotation alone does not account for it: rounding after a rotation matches plain rounding within 0.3 points. What remains is RaBitQ's per-word correction and its estimator. Which of the two matters was not tested.
- **What is counted.** At five bits, the 256 codes take 1,280 bits per word and 4% of picks change. A working RaBitQ index also needs correction factors for each word, shared quantizer settings and an uncoded vector for the clue. The plot leaves those out.
- **Not the same guesser.** The quantized guesser keeps the clue's own vector; the projected guesser has only projected vectors on both sides.

**Would this save space for these 400 clues?** The original float16 coordinates occupy 400 × 256 × 2 = **204,800 bytes**. Five-bit codes occupy **64,000 bytes**. Keeping both takes **268,800 bytes** before adding correction factors and shared settings. Generating one clue vector when needed could avoid storing the full table, but the cost of the model or service that supplies it also belongs in that comparison. These counts describe uncompressed numeric payloads, excluding the word strings and working memory.

**How much of each ranking can we forget?** Shuffle the last 24 words any way you like. Every board has 25 words, so at least one outranks all 24. Now swap the words in places 375 and 376. Exactly one board changes its answer, the board made of the bottom 25 words.

In fact two rankings give the same answer on every board exactly when they agree through place 375. If they first differ there or earlier, at least 25 words remain after the common prefix. Deal both contenders and any 23 others from those remaining words. Each ranking picks its own contender.

For each clue, store the first 375 word IDs in order, breaking ties by index. Scan until you find a word on the board. At nine bits per ID the table takes 400 × 375 × 9 / 8 = **168,750 bytes** packed, or **300,000 bytes** with ordinary 16-bit integers. The [test](../tests/test_maps_quantize.py) packs and recovers the lists. A scan may take 375 tries.

That lookup table works only for the fixed vocabulary and ranking rule. It cannot score a new clue or recover a distance. The quantization experiment measures how approximate distances disturb choices. A claim about an efficient game implementation still needs a comparison of total storage and query time against this simpler option.

## Data

| Source | What it is | License | Committed |
|---|---|---|---|
| CSS Color Module Level 4 named colors, as `matplotlib.colors.CSS4_COLORS` | 148 names, 139 colors | part of matplotlib (PSF-based license) and the W3C specification | no; read from matplotlib |
| `maps/Pokemon.csv` | base stats of 800 Pokémon and forms ([Kaggle, Pokemon with stats](https://www.kaggle.com/datasets/abcsds/pokemon), version 2) | CC0 1.0 | already in the repository |
| `data/codenames-wordllama.npz` | 400 × 256 float16 unit vectors for the words of `codenames/words.txt` | wordllama's l2_supercat table is under the MIT license (wordllama 0.4.0.post1 on PyPI, pinned by SHA-256 in `codenames/fetch.py`) | yes, 191 KB |

`python -m maps.data` rebuilds the word vectors with `codenames.embed`; it needs the codenames group and network access to PyPI.

## Sources

<details>
<summary>Papers and implementations</summary>

- Ottosson, B. (2020). A perceptual color space for image processing. bottosson.github.io/posts/oklab. The Oklab matrices and test values.
- Held, M., and Karp, R. M. (1962). A dynamic programming approach to sequencing problems. *J. SIAM* 10(1), 196–210.
- Skilling, J. (2004). Programming the Hilbert curve. *AIP Conference Proceedings* 707, 381–387.
- Johnson, W. B., and Lindenstrauss, J. (1984). Extensions of Lipschitz mappings into a Hilbert space. *Contemporary Mathematics* 26, 189–206.
- Dasgupta, S., and Gupta, A. (2003). An elementary proof of a theorem of Johnson and Lindenstrauss. *Random Structures and Algorithms* 22(1), 60–65. Theorem 2.1's bound is `jl.k_needed` with β = 0.
- Achlioptas, D. (2003). Database-friendly random projections: Johnson-Lindenstrauss with binary coins. *JCSS* 66(4), 671–687. Theorem 1.1's bound and both matrices.
- Hinton, G., and Roweis, S. (2002). Stochastic neighbor embedding. *NIPS* 15.
- van der Maaten, L., and Hinton, G. (2008). Visualizing data using t-SNE. *JMLR* 9, 2579–2605. Cost, gradients, and the optimizer of section 3.4.
- Venna, J., and Kaski, S. (2001). Neighborhood preservation in nonlinear projection methods: an experimental study. *ICANN 2001*, LNCS 2130, 485–491. Trustworthiness, and SOMs found more trustworthy than MDS-based maps; reproduced in kind on the Pokémon.
- Venna, J., and Kaski, S. (2006). Local multidimensional scaling. *Neural Networks* 19, 889–899. The formulas for T(k) and C(k), and the handling of ties.
- Venna, J., Peltonen, J., Nybo, K., Aidos, H., and Kaski, S. (2010). Information retrieval perspective to nonlinear dimensionality reduction for data visualization. *JMLR* 11, 451–490. Precision and recall of neighbor retrieval; SNE as smoothed recall.
- Gao, J., and Long, C. (2024). RaBitQ: quantizing high-dimensional vectors with a theoretical error bound for approximate nearest neighbor search. *Proc. ACM on Management of Data* 2(3), 167. The method behind qntz's quantizer.
- qntz 0.1.3 (github.com/arclabs561/qntz; PyPI `qntz`), MIT or Apache-2.0. RaBitQ codes and distance estimates.
- Böhm, J. N., Berens, P., and Kobak, D. (2022). Attraction-repulsion spectrum in neighbor embeddings. *JMLR* 23(95), 1–32. The kNN affinities (section 3.1), their Figure 4 on MNIST, and the t-SNE loss as attraction plus repulsion (equation 1).
- Kobak, D., and Berens, P. (2019). The art of using t-SNE for single-cell transcriptomics. *Nature Communications* 10, 5416. The scaling of the PCA start.
- Kobak, D., and Linderman, G. C. (2021). Initialization is critical for preserving global data structure in both t-SNE and UMAP. *Nature Biotechnology* 39, 156–157. The case for the PCA start.
- Székely, G. J., Rizzo, M. L., and Bakirov, N. K. (2007). Measuring and testing dependence by correlation of distances. *Annals of Statistics* 35(6), 2769–2794. Distance correlation.
- Kohonen, T. (1982). Self-organized formation of topologically correct feature maps. *Biological Cybernetics* 43, 59–69.
- Kiviluoto, K. (1996). Topology preservation in self-organizing maps. *Proc. ICNN 1996*, 294–299. Topographic error.

</details>

## Open questions

- Which shelf order do people prefer under specified viewing conditions? CIEDE2000 reverses the Oklab optimum and greedy ordering, but the mathematical comparison supplies no preference data.
- A NeRV sweep (λ KL(P‖Q) + (1 − λ) KL(Q‖P)) would trace the whole frontier between precision and recall on these data; λ = 1 is SNE, already implemented.
- How far apart are t-SNE's local minima on the Pokémon in cost? Over 20 seeds, T(10) runs from 0.966 to 0.972; the costs were not compared.
- Do kNN affinities match Gaussian ones on the Pokémon under openTSNE's optimizer (exaggeration 12 for 250 steps, learning rate n/12), as Böhm et al. ran them?
- How do T and C of a SOM move with grid size, and does Kohonen's batch algorithm reach the same scores?
- With clues from a larger vocabulary than the deck, and a giver who picks clues for a margin, do fewer picks change?

## Usage

```bash
uv run python -m maps.shelf     # every shelf method on the 139 CSS colors (about a minute)
uv run python -m maps.study     # results/maps.json and the .npz files (about an hour)
uv run python -m maps.study ranktsne guesses quantize   # the three newest sections (about 35 minutes)
uv run python -m maps.figures   # figures/*.svg from the results (seconds)
uv run --group maps --with jupyter jupyter lab maps/shelf.ipynb
```

```text
$ uv run python -m maps.shelf
HSV hue         jump 24.894  max_jump 0.940  T2 0.759  C2 0.833  T5 0.747  C5 0.815  (0.0 s)
Oklab hue       jump 25.655  max_jump 0.578  T2 0.744  C2 0.836  T5 0.736  C5 0.830  (0.0 s)
Hilbert curve   jump 12.510  max_jump 0.461  T2 0.944  C2 0.885  T5 0.914  C5 0.849  (0.0 s)
```

## Files

<details>
<summary>Modules and saved data</summary>

| File | What it does |
|---|---|
| `colors.py` | sRGB to Oklab, HSV hue, the CSS colors, distance matrices |
| `color_difference.py`, `shelf_distance.py` | CIEDE2000 with D65 CIELAB, the three-book reversal, and both scores on the saved and reoptimized shelves |
| `paths.py` | total jump, brute force, Held-Karp, the integer program, nearest neighbor, 2-opt, the Hilbert index |
| `shelf.py` | the seven shelf methods and their scores |
| `ranks.py` | trustworthiness, continuity (with ties), precision and recall |
| `sne.py` | perplexity search, SNE, symmetric SNE and t-SNE costs and gradients, the optimizer |
| `jl.py` | random matrices, distortion, the bounds, the exact χ² tail, the variance formula |
| `som.py` | Kohonen's online SOM, quantization and topographic error, U-matrix |
| `ranktsne.py` | t-SNE with kNN and Gaussian affinities, random and PCA starts, distance correlation |
| `guesses.py` | the guesser's pick before and after a map: the exact count, brute force, sampling |
| `quantize.py` | the same pick with quantized words: RaBitQ through qntz, rounding, rounding after a rotation |
| `portable.py` | exp, log, cube root, power, atan2 and principal axes that give the same bits on every machine |
| `data.py` | the three point sets |
| `study.py`, `results/` | every quoted number, cached for the notebooks; `ranktsne.npz` holds the PCA-start maps |
| `draw.py`, `figures.py`, `figures/` | shelves of spines and the README's figures |
| `shelf.ipynb`, `jl.ipynb`, `sne.ipynb`, `som.ipynb` | the four notebooks |

</details>
