# Which book belongs next to black?

Take three books in the CSS colors black, midnightblue and darkslategray. Which one belongs in the middle if you want the least total color change?

![Two three-book shelves. Oklab puts midnightblue between black and darkslategray. CIEDE2000 puts darkslategray in the middle. Every book keeps its size and color.](../figures/shelf-distance.svg)

| Adjacent colors | Oklab distance | CIEDE2000 difference |
|---|---:|---:|
| Black and midnightblue | 0.322 | 27.325 |
| Black and darkslategray | 0.405 | 24.308 |
| Midnightblue and darkslategray | 0.181 | 27.230 |

Oklab gives **black → midnightblue → darkslategray**. CIEDE2000 gives **black → darkslategray → midnightblue**. Every three-book shelf uses two of the three pairs. Leave out the most expensive pair to minimize the sum. The two formulas disagree about which pair that is. Reversing the shelf gives the same sum.

These formulas have different units. Compare entries within a column. CIEDE2000 here uses CIELAB relative to the sRGB D65 white and sets all three viewing factors to one. It includes corrections depending on the pair's lightness, chroma and hue. There is no fixed rescaling of the Oklab distances that could produce this reversal.

## What changes on all 139 colors?

First keep the existing orders fixed and change only the score. The ordering that minimizes Oklab distance now loses to the existing greedy ordering. Then let the integer program rearrange the books for CIEDE2000.

| Ordering | Total Oklab distance | Total CIEDE2000 difference |
|---|---:|---:|
| Oklab optimum | 8.133 | 1,251.398 |
| Existing Oklab greedy + 2-opt | 8.342 | 1,238.013 |
| CIEDE2000 optimum | 9.252 | 1,069.485 |

Under CIEDE2000, the Oklab optimum has about 17% more total difference than the new optimum. The new optimum has about 14% more Oklab distance than the original one. Running greedy + 2-opt directly on the CIEDE2000 differences gives 1,086.803, about 1.6% above the new optimum. Those gains come from changing what the algorithms are allowed to optimize. The SOM and t-SNE orders in this comparison remain the saved Oklab-trained orders.

The earlier tension between the least total change and the smallest worst change also depends on the formula. Under Oklab, the shortest path's worst step is 0.407, while the SOM attains the lower bound of 0.322. Under CIEDE2000, the new shortest path attains both objectives. Every shelf needs a neighbor for black. Of all 138 candidates, darkslategray is closest at 24.308. No step of the new shortest path exceeds that bound. The old SOM's worst step is 27.325.

This proves optimality for the largest step using only a valid ordering and one row of the difference matrix. Optimality for the total still relies on the integer program, solved with HiGHS at zero reported gap. Its arithmetic is floating point. Three smaller seven-book runs agree with trying every ordering.

## What the check establishes

The comparison settles the question about these saved shelves. It supplies no perceptual experiment showing that people prefer the CIEDE2000 optimum. CIEDE2000 was developed for small industrial color differences. A shelf containing black and saturated colors also creates large differences, so treating either formula as a universal measure of visual smoothness would need evidence beyond this optimization.

The formula follows equations 2–22 of [Sharma, Wu and Dalal (2005)](https://doi.org/10.1002/col.20070). Their [implementation notes and supplementary tests](https://hajim.rochester.edu/ece/sites/gsharma/ciede2000/) warn that the original worked examples miss several common errors. All 34 published rows were checked against this implementation in both argument orders, within 0.00005 of the four-decimal values. The committed tests retain selected numerical checks for signed differences, a neutral color and the mean-hue boundary. This validates the formula, without establishing which colors people consider neighbors.

The sRGB-to-XYZ matrix and the D65 white follow the [W3C CSS Color 4 conversions](https://www.w3.org/TR/css-color-4/#color-conversion-code). The CIELAB conversion keeps D65 throughout. CSS `lab()` uses D50 after chromatic adaptation, so its coordinates cannot be substituted directly in this comparison. No new measured color dataset is used.

Run `python -m maps.shelf_distance` to rebuild [the scores and the new optimal order](shelf-distance.json). Existing orders stay in `maps.json`. The tests re-score the orders, independently try every three-book ordering and check the black-neighbor lower bound. This check leaves the original notebook's explicitly Oklab results intact.
