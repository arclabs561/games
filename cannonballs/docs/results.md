The paper proves the three counting formulas.

| Pile | Number of balls |
|---|---|
| Square, $n$ layers | $n(n + 1)(2n + 1)/6$ |
| Tetrahedral, $n$ layers | $n(n + 1)(n + 2)/6$ |
| Oblong, base $a$ by $b$ | $a(a + 1)(3b - a + 1)/6$ |

Which layer counts give a flat square or triangle? These are the published complete lists.

| Pile → flat shape | Layers |
|---|---|
| Square → square | {{lucas_brute:and}} |
| Square → triangle | {{coincidences.square pile / triangle:and}} |
| Tetrahedral → square | {{coincidences.tetrahedral / square:and}} |
| Tetrahedral → triangle | {{coincidences.tetrahedral / triangle:and}} |

The square-pile lists are due to Watson (1918) for squares and Finkelstein and London (1972) for triangles. The tetrahedral lists are due to Meyl (1878) for squares and Avanesov (1967) for triangles.

Only the single-ball square pile is a cube. The paper proves this using Euler's theorem.

For a base $a$ by $a + c$, some pile of at least two layers is a square for $c$ = {{oblong_shapes_with_square:and}}, and no other $c$ up to 20. At $c = 2$ the complete list is {{oblong_shapes.2:and}} layers. For a base $a$ by $2a - 1$, it is {{oblong_ridge:and}}. Sage computes these integer points in `curves.py`, reproducing Puzzling 99084 for the last shape.

Cutting off the top leaves a run of consecutive squares. A positive run can add to a square for {{truncated_found:and}} layers, and no other number up to 30. These exclusions use remainders (OEIS A001032). For 25 layers the only nonnegative start is zero, proved in the paper.

**Contacts.** A square pile has $2n^2(n - 1)$ touching pairs, {{pile24.touching_pairs}} at 24 layers. A tetrahedral pile has $(n - 1)n(n + 1)$. Inside them, the balls that touch twelve others form a square pile of $n - 3$ layers for $n \ge 4$ ({{pile24.balls_by_neighbors.12}} of the {{pile24.balls}}), or a tetrahedral pile of $n - 4$ layers for $n \ge 5$. The paper proves these counts. Smaller piles have no ball with twelve neighbors.

For an oblong pile of short side $a$, some length works exactly when $a$ leaves remainder 1 on division by 3, or the multiple of 3 among $a$ and $a + 1$, divided by 3, is $9^k(3j + 2)$ for nonnegative integers $j$ and $k$. It holds for 7/12 of all short sides in the long run.

The Pell walk finds no further square piles below 10<sup>{{bounds.digits}}</sup> layers. The [checks below](#how-the-results-are-checked) give the independent searches and their bounds.
