# P107: unique-team tie replay (exploratory)

Counting each distinct complete team once in practice ties changed four selected
teams across the two arms. Re-evaluating those teams on the original held-out
schedules gives expanded minus positional **0.02 wins** (95% original-run
cluster bootstrap **-0.22 to 0.25**).
Original estimate: 0.02; original interval:
[-0.22159090909090912, 0.2518939393939394]. The advancement gate did not pass.

All 264 pairs remain in the estimate, grouped by eight original runs. This is
exploratory because opponents were reused after inspecting the original result.
It is not an independent confirmation or an equivalence test. The correction
removes duplicate fallback positions; it does not change either mating pool.

Requested replay streaks: 16; unique inputs: 8;
verified cached inputs: 0; new simulations: 8.
Runtime: 42.3 seconds, six workers, $0. Full scores and changed
selections are in [p107-unique.json](p107-unique.json). The original study remains
unchanged. The reusable `pokemon.p107_unique.winner` checks duplicate scores
and returns the selected original position among unique complete teams.
