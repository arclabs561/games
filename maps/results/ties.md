# Equal neighbors should survive a change of row order

The Pokémon data contain equal distances. If the tenth and eleventh neighbors
tie, keeping whichever happens to appear first in the table changes a map's
score when its rows are reordered. The geometry has not changed.

## Convention

Order each group of equally distant original neighbors uniformly at random.
For each such order, score the best and worst ways of ordering ties on the map,
then average each endpoint over the original orders. The reported midpoint
remains the mean of the two endpoints. When original distances are distinct,
this is the existing Venna–Kaski convention exactly. The extension to original
ties is our explicit convention.

The endpoints describe map uncertainty conditional on an original ordering.
Their expectations need not bound the score for every original ordering. In
particular, identical geometries with ties can have a midpoint below one.

For precision and recall, give each original tied neighbor its probability of
entering the relevant set. Do the same independently on the map. Multiply the
two probabilities to get its expected hit contribution. This independence
convention also means identical tied geometries need not score one.

For example, suppose four original neighbors are equally close and the task
asks for two relevant neighbors. Each has probability one half of belonging
to that pair. Retrieving any one of them earns one half of a hit on average.
Giving all four full credit would answer a different question with a larger
relevant set. The chosen convention keeps the requested neighborhood size fixed.

## Computing the expectation

Suppose one original distance group has a members, and b of those also tie at
one mapped distance. Fix a member. Its position r in the original group is
uniform on 0 through a − 1. Conditional on r, the b − 1 other members of its
mapped subgroup occupy a uniform subset of the other a − 1 positions. The
probability that s precede it is

    choose(r, s) choose(a − 1 − r, b − 1 − s) / choose(a − 1, b − 1).

Add r to the first possible original rank. On the map, add s to the first
possible best rank, or b − 1 − s to the first possible worst rank. Weight the
ordinary trustworthiness and continuity penalties by these joint probabilities.
No random samples or factorial enumeration are needed by the implementation.

`tests/test_maps_ties.py` checks this calculation against every compatible
ordering of tiny examples, and checks simultaneous row and column permutations
of the saved Pokémon map. The kNN optimizer still uses its specified ordering
by index when choosing among tied training neighbors. This correction changes
the evaluation, while leaving those trained maps fixed.

## Replay

The hypothesis before replay was that the small score changes would preserve
the conclusions about five-, ten- and twenty-neighbor comparisons. The source
snapshot was `65285f4`. Replay the existing deterministic runs with
`uv run python -m maps.study sne som ranktsne`. The original data are the 705
distinct Pokémon stat lines used by `maps.data.pokemon`. The colors and word
vectors have no tied original distances, so their scores need no correction.

The existing Pokémon runs were replayed with the same optimizer, seeds and
starts. Only their rank scores changed. The seed-0 t-SNE continuity at ten
neighbors is now 0.952240, independent of row order. Before the correction,
ten permutations of its saved coordinates gave 0.952080 through 0.952416.

| Paired kNN minus Gaussian score | Previous mean and 95% interval | Corrected mean and 95% interval |
|---|---|---|
| T(5) | −0.0105 (−0.0110 to −0.0099) | −0.0105 (−0.0110 to −0.0099) |
| T(10) | −0.0006 (−0.0014 to 0.0002) | −0.0006 (−0.0014 to 0.0002) |
| T(20) | 0.0052 (0.0044 to 0.0060) | 0.0052 (0.0044 to 0.0060) |
| C(5) | −0.0076 (−0.0080 to −0.0072) | −0.0075 (−0.0079 to −0.0071) |
| C(10) | −0.0001 (−0.0006 to 0.0004) | −0.0001 (−0.0006 to 0.0004) |
| C(20) | 0.0010 (0.0006 to 0.0014) | 0.0010 (0.0006 to 0.0014) |

These are the same twenty pairs of seeds. The comparison still changes with
neighborhood size. kNN loses at five neighbors, the ten-neighbor differences
include zero, and kNN wins at twenty. This correction does not explain away
that pattern. The SOM's favorable continuity at ten neighbors changes from
0.9213 to 0.9212, and t-SNE's from 0.9523 to 0.9522, leaving their order intact.
The two SOM trustworthiness endpoints still straddle t-SNE after averaging
original ties.
