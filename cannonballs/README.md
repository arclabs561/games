# Cannonballs

<!-- shared:summary -->

Spread out a square pile of 24 layers and the 4,900 cannonballs make a flat square, 70 on a side. Watson proved in 1918 that the only other square pile you can lay out this way is a single ball.

<!-- /shared -->

![4,900 balls as a square pile of 24 layers and as a flat square of 70 by 70](pile.svg)

[Paper](https://github.com/arclabs561/games/releases/latest/download/cannonballs.pdf) · [Phone edition](https://github.com/arclabs561/games/releases/latest/download/cannonballs-phone.pdf)

The pictures explain the counting formulas. The paper reduces Lucas's problem to two Pell equations and cites the published proofs for the final step. Its test for which oblong widths permit a square is proved in full.

## Two piles of 100

On a 4 by 11 base the layers hold 44, 30, 18 and 8 balls. On a 5 by 8 base they hold 40, 28, 18, 10 and 4. Both spread out to the same 10 by 10 square. Could two piles with four and five layers each give a square if the bases had the **same difference** between their sides?

Call that difference c. One more column on the base adds one column to each layer. Four layers gain 4 + 3 + 2 + 1 = 10 balls. Five gain 15. Start at c = 0 and the two totals are therefore 30 + 10c and 55 + 15c.

**No single gap works for both.** Both totals are multiples of five. A square divisible by five is divisible by 25, since its side must be divisible by five. But the two totals add to 85 + 25c, ten more than a multiple of 25.

Which gaps work for just one pile?

- A square divisible by 10 has a side divisible by both 2 and 5. Write its side as 10s. Four layers work exactly when c = 10s² − 3 for a positive integer s.
- For five layers the side must be 5t. Solving gives c = (5t² − 11)/3. This is a nonnegative integer exactly when t is at least 2 and is not divisible by 3, since squares leave remainder 0 or 1 modulo 3.

The first choices, s = 1 and t = 2, give the two piles of 100.

**Change four layers to seven.** A gap of 23 now works for both piles. The 5 by 28 base gives 400 balls and the 7 by 30 base gives 784. The next common gap is 183,703. Section 9.1 of the [paper](https://github.com/arclabs561/games/releases/latest/download/cannonballs.pdf) gives a rule that generates infinitely many gaps. Running it backwards proves it misses none.

A gap of two misses both families. Try seven layers instead. The total is 140 + 2 × 28 = 196, a 14 by 14 square. Allowing *any* length makes 7/12 of all short sides work in the long run. Fixing the gap asks a different question.

## Piles as modeled

<!-- shared:rules -->

- A **triangle** of side $n$ has rows of 1, 2, ..., $n$ balls. A **square** of side $n$ has $n$ rows of $n$.
- A **tetrahedral pile** of $n$ layers is a stack of triangles of side 1 to $n$, and a **square pile** a stack of squares of side 1 to $n$. Each ball above the bottom rests in the hollow between three or four balls below.
- An **oblong pile** on an $a$ by $b$ base, with $a \le b$, has layers $a$ by $b$, $a - 1$ by $b - 1$, and so on, up to a ridge of $b - a + 1$ balls.
- The balls sit at points of the face-centered cubic lattice. Two balls touch when their centers are one diameter apart.

<!-- /shared -->

## Results

Exact unless marked.

<!-- shared:results -->

The paper proves the three counting formulas.

| Pile | Number of balls |
|---|---|
| Square, $n$ layers | $n(n + 1)(2n + 1)/6$ |
| Tetrahedral, $n$ layers | $n(n + 1)(n + 2)/6$ |
| Oblong, base $a$ by $b$ | $a(a + 1)(3b - a + 1)/6$ |

Which layer counts give a flat square or triangle? These are the published complete lists.

| Pile → flat shape | Layers |
|---|---|
| Square → square | 1 and 24 |
| Square → triangle | 1, 5, 6 and 85 |
| Tetrahedral → square | 1, 2 and 48 |
| Tetrahedral → triangle | 1, 3, 8, 20 and 34 |

The square-pile lists are due to Watson (1918) for squares and Finkelstein and London (1972) for triangles. The tetrahedral lists are due to Meyl (1878) for squares and Avanesov (1967) for triangles.

Only the single-ball square pile is a cube. The paper proves this using Euler's theorem.

For a base $a$ by $a + c$, some pile of at least two layers is a square for $c$ = 2, 3, 5, 7, 10, 13, 15, 16 and 17, and no other $c$ up to 20. At $c = 2$ the complete list is 7, 14 and 168 layers. For a base $a$ by $2a - 1$, it is 1, 6 and 49. Sage computes these integer points in `curves.py`, reproducing Puzzling 99084 for the last shape.

Cutting off the top leaves a run of consecutive squares. A positive run can add to a square for 1, 2, 11, 23, 24 and 26 layers, and no other number up to 30. These exclusions use remainders (OEIS A001032). For 25 layers the only nonnegative start is zero, proved in the paper.

**Contacts.** A square pile has $2n^2(n - 1)$ touching pairs, 26,496 at 24 layers. A tetrahedral pile has $(n - 1)n(n + 1)$. Inside them, the balls that touch twelve others form a square pile of $n - 3$ layers for $n \ge 4$ (3,311 of the 4,900), or a tetrahedral pile of $n - 4$ layers for $n \ge 5$. The paper proves these counts. Smaller piles have no ball with twelve neighbors.

For an oblong pile of short side $a$, some length works exactly when $a$ leaves remainder 1 on division by 3, or the multiple of 3 among $a$ and $a + 1$, divided by 3, is $9^k(3j + 2)$ for nonnegative integers $j$ and $k$. It holds for 7/12 of all short sides in the long run.

The Pell walk finds no further square piles below 10<sup>10,000</sup> layers. The [checks below](#how-the-results-are-checked) give the independent searches and their bounds.

<!-- /shared -->

## Where the count lands

![How many balls each square pile of 1 to 60 layers is from the nearest square, on a log scale; only 1 and 24 are exactly squares, on their own row, and 2, 47 and 48 are one ball away](gaps.svg)

For each square pile, the plot shows how many balls it is from the nearest square. Only the piles of 1 and 24 layers are exactly squares; they sit on their own row, since a log scale has no place for 0. Three piles miss by a single ball: 2 layers (5 balls, one more than 2²), 47 layers (35,720, one short of 189²) and 48 layers (38,024, one short of 195²).

## How the results are checked

<!-- shared:checks -->

- Each count formula is compared with a pile built ball by ball, for up to 12 layers. The same code checks that no two balls overlap and that each ball above the bottom rests on at least three below.
- Touching pairs are counted two ways: by looking up each ball's twelve possible neighbors, and by measuring every pair. Both agree with the first terms of OEIS A035006 and A007531.
- For Lucas's problem, the Pell walk and a plain search agree up to 10,000,000 layers. A test checks that the walk lists every candidate up to a million.
- The proof for cubes is compared with a search of every square pile up to 10<sup>18</sup> layers. A test checks the two remainder steps of the proof for every remainder on division by 7, and that $x^3 + 1 = 2z^3$, the case of Euler's theorem the proof uses, has no whole-number solution with $x$ from −10,000 to 10,000 other than $x = 1$ and $x = -1$.
- The rule for oblong piles is compared with two methods that use no theory: whether some square leaves the right remainder, for a up to 300, and trying every length, for a up to 40.
- For oblong piles of a fixed shape, the whole-number points that Sage finds on each curve give the same widths as a search of every $a$ up to 100,000, for $c$ up to 20 and for the $a$ by $2a - 1$ base. A test checks that every listed point lies on its curve and that the widths follow from the points.
- Every row of the table of coincidences is reproduced by search up to 1,000,000 layers, and the runs of squares match OEIS A001032.
- `report.py` writes every quoted number to `results.json`. Tests rerun it with smaller bounds and compare. Other tests check the committed figures, and that the shared sections of the README are what `tools/sync_docs.py` writes from `docs/` and `results.json`.

<!-- /shared -->

## Sources

The write-up cites every published result it uses. The main ones:

- Lucas's question ([numdam](https://www.numdam.org/item?id=NAM_1875_2_14__336_0)), Watson (1918), and Anglin, [*The square pyramid puzzle*](https://doi.org/10.2307/2323911) (1990), for Lucas's problem.
- Meyl's solution of question 1194 ([numdam](https://www.numdam.org/item/NAM_1878_2_17__464_1.pdf)), Avanesov (1967), Finkelstein and London (1972), and Beukers and Top (1988), for the other coincidences.
- Euler, *Vollständige Anleitung zur Algebra*, volume 2 (1770), §247, and Bennett (2001), for the proof about cubes. The same argument is in the MathPages note [One In The Chamber](https://www.mathpages.com/home/kmath445.htm).
- Beeckmans (1994), for runs of squares.
- The OEIS entries [A001032](https://oeis.org/A001032), [A007531](https://oeis.org/A007531), [A035006](https://oeis.org/A035006), [A053611](https://oeis.org/A053611) and [A224421](https://oeis.org/A224421).
- [Puzzling Stack Exchange question 99084](https://puzzling.stackexchange.com/questions/99084), for the oblong pile on an a by 2a − 1 base. Its text is under CC BY-SA 4.0; only its result is used here.
- For relatives: Hales, [*Cannonballs and honeycombs*](https://www.ams.org/notices/200004/fea-hales.pdf) (2000); Conway and Sloane, [*Lorentzian forms for the Leech lattice*](https://neilsloane.com/doc/Me91.pdf) (1982); and Cohn, Kumar, Miller, Radchenko and Viazovska, [*The sphere packing problem in dimension 24*](https://doi.org/10.4007/annals.2017.185.3.8) (2017).

No data files are used.

## Open questions

<!-- shared:open -->

- **A short proof for the tetrahedral pile of 34 layers.** Avanesov's proof that 7,140 is the last number that is both a triangle and a tetrahedral pile uses heavy machinery. Is there a proof by Pell equations and remainders, like Anglin's for Lucas's problem?
- **Oblong piles of every fixed shape.** For a base of $a$ by $a + c$, the squares are known exactly for each $c$ up to 20<!--raw-typst  (@tab-shapes)-->, one elliptic curve at a time. Is there a rule for which $c$ allow a pile of two or more layers that holds a square, as there is for a fixed short side<!--raw-typst  (@thm-oblong)-->? Up to 20, no curve of rank 0 gives one, and some curves of rank 1 give none either.
- **Other packings.** The piles here are pieces of the face-centered cubic packing. A pile can also be built with each new layer turned the other way, as in the hexagonal close packing, which is equally dense. Which pile shapes stay stable then, and how do their counts and touching pairs change?

<!-- /shared -->

## Usage

```bash
uv run python -m cannonballs.piles      # counts, and touching pairs of the 24-layer pile
uv run python -m cannonballs.lucas      # the searches, with default bounds
uv run python -m cannonballs.report     # writes results.json and gaps.csv (about half a minute)
uv run python -m cannonballs.figures    # writes pile.svg and gaps.svg
uv run --with passagemath-schemes --with passagemath-pari --with passagemath-flint \
  --with passagemath-eclib --with passagemath-symbolics \
  python -m cannonballs.curves          # writes curves.json; Sage is a large download (about 2 GB)
uv run tools/sync_docs.py cannonballs  # fills the README's shared sections from docs/ and results.json
uv run tools/typst_vendor.py cannonballs/cannonballs.typ --all   # the PDF, the phone PDF and the HTML page
```

```
$ uv run python -m cannonballs.lucas 1000000 1000
square piles that are squares, n <= 1,000,000: [1, 24]
  brute force took 0.3 s
case (1, 2, 3) survives every modulus up to 200
case (2, 1, 3) ruled out mod 3
case (1, 6, 1) ruled out mod 3
case (6, 1, 1) survives every modulus up to 200
case (2, 3, 1) ruled out mod 3
case (3, 2, 1) ruled out mod 3
by Pell equations, n < 10^1000: {(6, 1, 1): [24], (1, 2, 3): [1]}
  walked {(6, 1, 1): 502, (1, 2, 3): 654} solutions in 0.0 s
...
```

The two cases that survive hold the real solutions 1 and 24, so no remainder test can rule them out; the Pell walk handles them.

Only the Python standard library is needed, except for `curves.py`, which needs Sage (passagemath 10.8.14 was used). The tests check `curves.json` without Sage.

## Files

- `piles.py`: counts, piles built ball by ball, touching pairs.
- `lucas.py`: Lucas's problem, the six cases, the Pell walk, other coincidences, runs of squares, oblong piles.
- `report.py`: writes `results.json` and `gaps.csv`.
- `figures.py`: writes `pile.svg` and `gaps.svg`.
- `curves.py`: the whole-number points of the elliptic curve for each oblong shape, with Sage; writes `curves.json`.
- `docs/`: the sections that the README and the write-up share, with placeholders for the numbers in `results.json`.
- `cannonballs.typ`: the write-up; `cannonballs.pdf` and `cannonballs-phone.pdf` are built from it.
