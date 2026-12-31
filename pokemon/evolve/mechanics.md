- Order: whoever switches does so first. Then moves go by `priority`, then by speed, and at equal speed by chance.
- A switch takes the turn, so the move of the other side hits the one that comes in. After a faint the next one comes in without a hit. Whoever leaves loses its stages and its confusion and is seeded no more, but keeps its status.
- `damage`, `give`, `take`, `faster`, `wear` and `regains` have all of what follows in them already. What only the next turns bring, they do not.
- Stages go from -6 to 6. Each one up adds a half to a stat, and n down divide it by 1 + n/2. For accuracy and evasion it is a third in place of a half.
- A Pokémon has one status at a time. "burn" takes 1/8 of the health each turn and halves physical damage. "poison" takes 1/8. "badPoison" takes 1/16 in the first turn, 2/16 in the second and so on, and starts anew when it leaves.
- "paralysis" cuts speed to a quarter, and in one turn of four the Pokémon does nothing.
[2] - "sleep" costs one to six turns. "freeze" ends in one turn of ten.
[3] - "sleep" costs one to four turns. "freeze" ends in one turn of five, or when a Fire move hits.
- `confused` lasts for up to four moves, and half of them hit the user in place of the foe.
- One hit in sixteen is critical and does double. A move with `moreCrits` has that more often.
[2] - One layer of hazards takes 1/8 of the health of whoever comes in, except the type Flying.
[3] - Hazards take 1/8, 1/6 or 1/4 of the health of whoever comes in, with one, two or three layers, except of the type Flying and those that hover.
- `myScreens` and `foeScreens` last five turns. `physical` and `special` halve that damage, and `status` stops statuses.
[2] - Weather lasts five turns.
[3] - Weather from a move lasts five turns, from an ability until other weather comes.
- `blocks` works half as often each time it is used again in a row. `decoy` costs 1/4 of the health and stands until it has taken that much damage.
- Much of this is chance. `accuracy`, `knockout`, `inflictChance`, `flinch` and `statChance` are chances, those of one action are independent of each other, and how long sleep lasts, the size of a hit and all that the
  foe hides are uncertain too. Only the battle counts in the end, not the health on the way. So of two actions with the same mean, the one that varies less is better for the side that is ahead, and the one that
  varies more for the side that is behind.
