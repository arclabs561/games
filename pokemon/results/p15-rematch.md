# Do the better moves survive Emerald's own trainer AI?

Yes, on ordinary late encounters. The Tower is also harder than
[P14](p14.md) suggested. The [plan](../../experiments/plans/P15-rematch.md) replayed
P14's four frozen teams on 1,400 fresh encounters, once against P14's
approximate opponent and once against an opponent that runs the cartridge's AI
script.

| Lead | Opponent | Stock moves | Revised moves | Change in points | Paired 95% interval |
|---|---|---:|---:|---:|---:|
| Salamence | Script | 401 (28.6%) | 592 (42.3%) | +13.64 | +11.36 to +16.14 |
| Metagross | Script | 552 (39.4%) | 768 (54.9%) | +15.43 | +13.21 to +17.86 |
| Salamence | Approximate | 675 (48.2%) | 819 (58.5%) | +10.29 | +7.00 to +13.43 |
| Metagross | Approximate | 769 (54.9%) | 1,017 (72.6%) | +17.71 | +15.21 to +20.07 |

The scripted opponent lowered every team's win share, by 15.5 to 19.6
percentage points. All four intervals exclude zero. P14's absolute win rates
and streaks therefore overstate how these teams would do.

## Streaks

Each row has 20 separate starts, ending at the first non-win.

| Team | Median, script | Silver, script | Median, approximate | Silver, approximate |
|---|---:|---:|---:|---:|
| Salamence, stock | 20 | 0 | 21 | 0 |
| Salamence, revised | 20 | 0 | 26 | 0 |
| Metagross, stock | 20 | 0 | 26 | 1 |
| Metagross, revised | 20.5 | 0 | 27 | 7 |

Against the script no team won 35 in a row. The best start reached 34. Medians
gather at 20 because battle 21 closes the third set of seven and draws from a
harder trainer range. With 20 starts per row these counts cannot rank teams.

## What was wrong with the old opponent

`AI_TryToFaint` takes a point from an attack that is not the strongest one
available. The approximation left this out, so without a knockout it chose
evenly among its attacks. It also penalized stat drops on healthy targets and
skipped `AI_CheckViability`. Every ordinary Frontier trainer runs the same three
scripts, so treating trainer IDs alike was correct.

## Limits

- The script guesses the player's ability from the species. A cartridge trainer
  remembers an ability or item once it is revealed.
- The last move to hit is kept when a later move misses. The cartridge clears it.
- The heuristic player, engine and random stream are unchanged from P14.
- One game reached the 1,000-turn limit and counts as a non-win.

## Reproduction

The run at a5c2793 played 15,047 games in 94 seconds with two processes. An
independent recount of the raw logs matched every total. The
[receipt](p15-rematch.json) holds seed-level counts and a hash of the traces, which stay
local.

    python -m pokemon.emerald_rematch --root PRET --sim SIM --out NEW_DIRECTORY
