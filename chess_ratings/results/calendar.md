# Can the question mark come back before tomorrow's game?

Play once a day against someone at your current rating, with their deviation
fixed at 60. Alternate colors, starting with White. Your deviation first drops
below 110 after game 10. That holds for **all 59,049 win/draw/loss records** of
length ten, using the full Lichess update, including changes to volatility.

Wait for game 11. The question mark returns after **7.94 to 8.13 hours**,
depending on the results. The tenth game only just clears the cutoff. A little
time restores enough uncertainty to cross it again.

| Time between games | First game below 110 | Records checked | Hours until it returns |
|---|---:|---:|---:|
| One day | 10 | 59,049 | 7.94–8.13 |
| Seven days | 11 | 177,147 | 8.90–10.28 |

These are exhaustive counts of possible results under the stated matching rule.
They give no probability distribution over those records. Opponents' deviations
stay fixed at 60 at the time each game starts. No human rating histories were
used. First crossing and remaining below the cutoff are different questions.

## What grows while you are away?

Lichess adds variance during inactivity. If your rating deviation is RD,
volatility is σ, and you wait d days, the new squared deviation is

```text
RD_new² = RD² + 0.21436 × d × (173.7178 × σ)².
```

The deviation itself grows as a square root. The factor 173.7178 converts from
Glicko-2 units to displayed rating points. Omitting it makes the added variance
about 30,178 times too small. Your rating and volatility stay fixed while you
wait. The next result updates both of them.

This affects the displayed question mark. In the pinned
[Lichess profile reader](https://github.com/lichess-org/lila/blob/63ce123/modules/rating/src/main/Perf.scala),
`reads` replaces the stored deviation by `liveDeviation` before it is displayed.
The calculation appears in
[scalachess](https://github.com/lichess-org/scalachess/blob/176d2f7/rating/src/main/scala/glicko/impl/RatingCalculator.scala),
and Lichess sets the daily factor in
[Glicko.scala](https://github.com/lichess-org/lila/blob/63ce123/modules/rating/src/main/Glicko.scala).
The corresponding `master` files still use these steps when read on December 15,
2026. Glickman's [worked example](https://www.glicko.net/glicko/glicko2.pdf)
defines the conversion and inactivity update in steps 2 and 6. Lichess chooses
its own time scale and skips the extra per-game increase.

## A tempting approximation fails at longer gaps

Freeze volatility at its initial value, 0.09. Each evenly matched game adds the
same information. Waiting adds the same variance. For squared deviation x in
Glicko-2 units, write a for the information from one game and b for the variance
added while waiting. Then

```text
x_next = (x + b) / (1 + a × (x + b)).
```

Its positive fixed point solves `a × x × (x + b) = b`. With a 21-day gap,
deviation approaches 105.84 immediately after each game, then grows to 110.91
before the next. The question mark returns every time. A gap below 24.70 days
allows a first crossing in this approximation, but staying below throughout
the gap needs less than 20.35 days. The floor of 45 has no effect on these
calculations.

At a 25-day gap, this approximation never crosses. The real volatility update
changes that answer.

| Repeated result pattern, 25 days between games | First game below 110 | Days since first game |
|---|---:|---:|
| Draw every game | 37 | 900 |
| Win as White, lose as Black | 158 | 3,925 |

These are specified records run through the update, with no forecast of how a
person will play. Both gradually reduce volatility. Draws reduce it faster, so
less uncertainty returns while waiting. Freezing volatility eventually gets the
yes-or-no answer wrong. With time gaps, even the deviation path depends on the
results. The back-to-back model's independence from results does not carry over.

Reproduce all tables with `uv run python -m chess_ratings.calendar`. The output
is [calendar.json](calendar.json). The tests enumerate every record in the first
table, bracket the moment when each example becomes provisional again, and
check the fixed point and both critical gaps by substituting them into the
production update. The result concerns Lichess's uncertainty measure. It does
not establish how long a player's rating takes to get within 100 points of
their playing strength.
