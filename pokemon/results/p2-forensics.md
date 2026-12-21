# P2 damage disagreement investigation

All five archived disagreements reproduce at the pinned Showdown revision. Each
attacker had been burned, switched out, and returned while still burned. The
archived harness resets `dirty[side]` to false on switching and discards the status token
in the switch condition. It therefore compares a burned physical attack with
unburned damage rolls.

| Battle key | Observed damage | Unburned range | Burned range |
|---|---:|---:|---:|
| p2-switch-34-60-13 | 79 | 138–163 | 69–81 |
| p2-switch-34-60-22 | 80 | 138–163 | 69–81 |
| p2-switch-34-60-27 | 81 | 138–163 | 69–81 |
| p2-switch-34-60-36 | 71 | 138–163 | 69–81 |
| p2-switch-11-62-0 | 156 | 276–326 | 138–163 |

Every observed value belongs to the exact set of halved rolls, beyond merely
falling within its range. The four Earthquake cases involve Garchomp returning
with burn after Cinderace's Flare Blitz. Kingambit was burned by Zapdos's Heat
Wave before switching away and later using Kowtow Cleave against Galarian
Slowking. All five replayed winners and agreement counts match the archived
provenance.

This resolves the cause of these five diagnostics. It does not establish full
accuracy of the policy or other unexamined cases. The damage policy also omits
status from its damage estimate. A future policy must model burn explicitly.
The current checker excludes status-bearing switch conditions
from its restricted checks. The archived records are unchanged.

The reproduction loads `pokemon/teams_showdown.py` from repository commit
`0280805821262f860f96d707d956d3c9b99ca3fc`, uses the current identical stream
driver, the committed team pool, and the five keys in `p2-provenance.json`.
Each key retains its original seed and side alternation. This is a diagnostic
replay of archived games, with no new optimization or statistical experiment.

Run `python -m pokemon.p2_forensics /tmp/p3-dome/pokemon-showdown/dist/sim` from the games root with the archived Git object available.
