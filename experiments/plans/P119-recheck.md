# P119 follow-up. Can the player act on a revealed immunity?

This is a selected diagnostic after observing repeated Waterfall into
Water Absorb during the P119 audit. Freeze before testing the change.
No new trainers, one local worker, $0, 10-minute ceiling.

Find every distinct P119 replay where the opposing Pokémon publicly
activated Water Absorb, Volt Absorb or Flash Fire. Replay each from
its original start with P70 plus one guard. After the ability appears
in the battle log, prefer a damaging alternative over another absorbed
attack if our move estimate finds one. Forget the reveal on switch.
Do not give the player the opposing build. Keep all untriggered decisions
unchanged until the first difference. Inspect differing moves, exact
win transitions, repeats, fallbacks and total turns. Keep the same seeds
and opponent. Subsequent randomness can diverge after a different choice.
This diagnoses the selected cases only. A general performance comparison
would require fresh tests of the whole revised player.
