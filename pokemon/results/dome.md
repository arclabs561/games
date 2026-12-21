# What changed after six generations?

Sharpedo, Gardevoir and Linoone formed one trio. Manectric, Walrein and Tentacruel formed the other. Together they won 74 of 96 fresh battles. The random search leader won 64. Both searches tried 28 ordered rosters including the same four founders.

| Generation | Best evolved wins / 48 | Best random wins / 48 |
|---|---:|---:|
| 0 | 30 | 30 |
| 1 | 31 | 30 |
| 2 | 36 | 34 |
| 3 | 36 | 34 |
| 4 | 38 | 36 |
| 5 | 38 | 36 |
| 6 | 39 | 36 |

Best-so-far scores cannot fall. The last leader descended from T04 through T09, T15 and T43. T43 tied the incumbent. Swapping Flygon for Sharpedo added one selection win. We never tested T43 on the fresh opponents, so that swap alone cannot explain the final advantage.

The [exploratory interval](dome-summary.json) for the fresh difference of +10.4 percentage points spans −2.1 to +22.9 points. Resample the 48 opposing trios in pairs across searches, keeping both halves together, with 10,000 draws and seed 0. Take nearest-rank 2.5% and 97.5% quantiles. This post hoc check conditions on the selected rosters and one box. Another search or another acquisition could reverse the result. T03 won the founder tie by draw order and scored 58/96.

## What the player knows

Both players see three species. For each attacker, sum its best move score against each opposing species. Take the top two attackers, leading with the first. In battle choose the available move with the highest power times accuracy, same-type bonus and type multiplier. Account for Flygon's immunity to Ground. Break ties in slot order. Switch only after a faint. Showdown resolves each battle with the actual stats, including burn and secondary effects. The separate tactical suggestion uses the player's stats and a neutral opponent with 16 IVs and 84 EVs per stat as a prior. It estimates damage and ignores some abilities and items. It never chooses the scored action.

Each slot has one fixed level 50 specimen per species. Sample natures and IVs independently, conditional on obtaining the listed ability. Allocate 252 EVs to an attacking stat. Give Speed four times the difference between 63 and its IV. This keeps the pre-nature Speed contribution constant. Put the remaining EVs up to 509 in HP. The odd HP point marks intentional level 50 play for the validator. Only Walrein carries a Sitrus Berry. Flygon uses TM26 and Camerupt learns Earthquake at level 37. The [Emerald learnsets](https://github.com/pret/pokeemerald/blob/6794a61d4d2d1efdc5a8002bd0fd05ac2a06f516/src/data/pokemon/level_up_learnsets.h) and [machine list](https://github.com/pret/pokeemerald/blob/6794a61d4d2d1efdc5a8002bd0fd05ac2a06f516/src/data/pokemon/tmhm_learnsets.h) are separate checks from Showdown's Gen III OU set validator.

This models neither the time to obtain a specimen nor a full save inventory. Each half enters separately. The fresh opposition comprises unseen triples of familiar specimens. The two halves each play all opponents. There is no elimination, tournament AI or claim about cartridge titles. See the [facility audit](frontier-rules.md) and [P3 plan](../../experiments/plans/P3.md).

## Replay

The run at 30c1d8b606836d4e12a18b3dedbbeef73b5cfc81 and its replay took about four seconds each on local CPU. The JSON matched byte for byte. Use new output paths for each invocation.

```sh
python -m pokemon.teams_showdown setup --dir /tmp/p3-dome
python -m pokemon.dome --sim /tmp/p3-dome/pokemon-showdown/dist/sim --live /tmp/progress.html --out /tmp/demo.json
python -m pokemon.dome_summary pokemon/results/dome.json
python -m pokemon.dome_view pokemon/results/dome.json /tmp/teams.html
python -m pokemon.dome_gallery pokemon/results/dome.json /tmp/gallery.html
```

The live page refreshes every two seconds until test scoring finishes. Optionally supply --portraits with a directory of PNGs named by National Dex number. The repository stores no portraits. The [record](dome.json) contains the engine and source revisions. Batches follow candidate order, then test key order. Within a batch, iterate over the two trios, then opponents in stored order. The candidate takes player one on even zero-based opponent indices. The seed label is dome-demo-{train or test}-{half}-{index}, with both indices starting at zero.
