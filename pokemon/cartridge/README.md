# Does Showdown play by the real game's rules?

This checks a simulator against the code of Pokémon Emerald itself. The code comes from
[pret/pokeemerald](https://github.com/pret/pokeemerald), a rebuild of the game in readable C. It has
no license, so the parts under test are cut out of a local checkout each time and never copied here.

```sh
python -m pokemon.cartridge.damage 60000 2
```

It looks for `pokeemerald` and a built `showdown` in `~/Data/Pokemon/Simulator`, and needs Node and a
C compiler. No ROM or emulator is involved.

## Damage

In 60,000 random attacks (seed 2), 59,411 gave the same damage. Of the 589 others, 461 differed by one
point. The causes found:

- **One weakness and one resistance.** The game halves and rounds down before it doubles, or the other
  way round, depending on its type table. Showdown cancels them first. Ice Beam into Water and Ground
  can lose one point in the game.
- **Explosion and Self-Destruct.** The game halves Defense before it applies raised or lowered Defense.
- **Thick Fat.** The game halves the attacker's Special Attack. Showdown halves the move's power.
- **Guts, Hustle and items that raise one type** round at different steps. These were not traced further.

With both Pokémon at level 100 (6,776 of another 60,000 attacks, seed 3), 83 differed, 69 of them by one
point. Five differed by more than 1% of the target's full HP. All five were hits for more than the
target had, or nearly so.

A remainder has not been explained. Both sides get the same stats from Showdown, so this does not test
the stat formula. It also leaves out moves whose power or type varies, Hidden Power, berries, Shedinja,
Castform, double battles, accuracy, status and turn order.
