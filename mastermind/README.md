# Mastermind

One player hides a row of four colored pegs. The other tries to guess it. After each guess you hear two numbers: how many pegs are the right color in the right place, and how many others are a right color in the wrong place.

There are six colors and they can repeat, so 1,296 codes are possible. How many guesses do you need? **Five are always enough, if you guess well.**

## Play it

You need [uv](https://docs.astral.sh/uv/) and a copy of this repository. Colors are the digits 1 to 6.

```
$ uv run python -m mastermind.play --hints
I have hidden 4 pegs. Each is a color from 1 to 6, and colors can repeat.
You have 10 guesses. Type one like 1123.

Guess 1: 1123
  1 in the right place, 1 right color but wrong place
  230 codes still fit
Guess 2: 1415
  1 in the right place, 1 right color but wrong place
  39 codes still fit
Guess 3: 1256
  1 in the right place, 1 right color but wrong place
  6 codes still fit
Guess 4: 1161
  1 in the right place, 2 right color but wrong place
  1 code still fits
Guess 5: 6116
You cracked it in 5 guesses.
```

Leave out `--hints` for a harder game. Use `--swap` to trade places: you hide a code, and the computer finds it within five guesses.

## Why was guess 4 a good idea?

Look at guess 4 above. After three guesses only six codes were left, and 1161 wasn't one of them. It couldn't win. Why play it?

| Secret | Right in place | Right in color only |
|---|---:|---:|
| 1364 | 2 | 0 |
| 1634 | 1 | 1 |
| 1661 | 3 | 0 |
| 2453 | 0 | 0 |
| 3155 | 1 | 0 |
| 6116 | 1 | 2 |

Every reply is different. Whatever you hear, you know the code, and guess 5 wins. Guess one of the six instead and you might win at once, but you might also be left with two codes and one guess. [`curiosities.py`](curiosities.py) checks all 1,296 guesses here. Of those, 58 make guess 5 certain, and none of the 58 can be the code.

## A deduction you can use at the table

Suppose you guess `1111` and nothing is right. Color 1 is absent. Now `1222` gets two in the right place and none in the wrong place. There must be exactly two twos, both among the last three places. The first place cannot be a two, or the reply would count a color in the wrong place.

```text
Position       1   2   3   4
Color 2        ×   ?   ?   ?    exactly two of these three places
Color 1        ×   ×   ×   ×
```

This opening comes from Wayne Goddard's [grid strategy](https://people.cs.clemson.edu/~goddard/papers/computerMastermindGrid.pdf). It picks guesses that are easy to reason about, not the ones that finish fastest. The [paper](https://github.com/arclabs561/games/releases/latest/download/mastermind.pdf) follows the example to its answer, 6232.

## What does it cost to be sure?

Suppose you play once against every possible code and add up your guesses.

| Strategy | Total guesses | Average | Most guesses for any code |
|---|---:|---:|---:|
| Best average | 5,625 | 4.340 | 6 |
| Best that never needs a sixth guess | 5,626 | 4.341 | 5 |

Being sure costs one extra guess across all 1,296 codes. No strategy always wins in four.

Koyama and Lai found both totals in 1993. A search here finds the same two, and a test replays both strategies against every code. See [how simpler strategies compare and how this was checked](results/strategies.md). That page also shows [who pays the extra guess](results/strategies.md#who-pays-the-extra-guess).

## Does the guarantee cost anything in Wordle?

No, on its original answer list. [Wordle](https://en.wikipedia.org/wiki/Wordle) was inspired by Mastermind. It came out in October 2021 and was played 4.8 billion times in 2023. You get six guesses at a five-letter word. Wordle marks each letter you typed. Mastermind gives only two totals, so you never learn which pegs earned them.

Bertsimas and Paskov ([2025](https://doi.org/10.1287/opre.2022.0434)) solved the game for its original 2,315 answers, each equally likely. The best average is 3.421 guesses, and the first word is SALET. That strategy already finds every answer within five guesses. These figures come from their paper and are not recomputed here. A different answer list could change them.

## Hack a Fallout terminal

Locked computers in Fallout 3 are Mastermind with words. One word on the screen is the password. Guess a word and you learn its likeness: how many letters are right and in the right place. Four wrong guesses lock you out.

Give `fallout3.py` the words on your screen. Type the likeness after each guess and it names the next one:

```
$ uv run python -m mastermind.fallout3 brain chair drink flame ghost heart knife light money night plant queen river sheep stone train water youth
18 candidates; guess PLANT (cracks 18 of 18 for certain)
Likeness? 0
7 candidates; guess QUEEN (cracks 7 of 7 for certain)
Likeness? 1
3 candidates; guess RIVER (cracks 3 of 3 for certain)
Likeness? 2
The password is WATER
```

![A dark terminal panel lists 18 five-letter words in two columns. A log on the right shows the guesses PLANT, QUEEN and RIVER with likeness 0, 1 and 2, then WATER as the one candidate left and an exact match.](figures/terminal.svg)

*A terminal screen and the helper's guesses on it, the same session as the transcript below. Grayed words have been tried.*

How much does good play help? We drew 1,000 screens of 20 words with four or five letters. That is the hardest kind of screen we tried.

| How you guess | Passwords cracked in four guesses |
|---|---:|
| Any word that still fits | 67.8% |
| The word that shares most letters with the others | 85.1% |
| Best possible | 92.5% |

These screens use a public word list, because the game's own list isn't available. They also ignore resets and bracket bonuses. See [every level, strategy and check](results/fallout.md).

### Does the word list change the answer?

A little. With common words only, best play cracks 93.94% of passwords instead of 92.85%. The gain is 1.09 percentage points (95% interval 0.85 to 1.33) on 5,000 new screens of each kind. The [full comparison](results/fallout.md#does-the-word-list-change-the-answer) explains one limit on how that run was checked.

## Read more

- **Paper:** The cost of a guarantee ([phone](https://github.com/arclabs561/games/releases/latest/download/mastermind-phone.pdf), [print](https://github.com/arclabs561/games/releases/latest/download/mastermind.pdf)). It has the proofs.
- **Puzzle:** [Which word guarantees a win in three guesses?](../QUESTIONS.md#mastermind)
- **Strategies:** [How five simple rules compare with the best](results/strategies.md)
- **Fallout:** [Every table](results/fallout.md), and [why a better first split can lose](results/first-guess.md)

## Open questions

- How does the game choose a screen's words, and are duds chosen to share letters with the password? A list of real screens would settle whether the ENABLE screens here are easier or harder than the game's.
- M1 found that a common-word cutoff changed the hardest row. Would a second frequency source give the same shift?
- Can a simple rule use the words within each reply group to choose the first guess? Comparing group sizes alone improves slightly on fresh ENABLE screens but can still choose a worse move.

## Run the code

```bash
uv run python -m mastermind.strategies             # five simple rules, about half a minute
uv run python -m mastermind.optimal 4 3            # best strategy for 4 colors and 3 pegs, under a second
uv run python -m mastermind.optimal --out mastermind/results   # the full game, about ten minutes; writes optimal.json
uv run python -m mastermind.fallout3 --best doctrines=3 batteries scorpions generated occasions   # next guess after DOCTRINES got 3
uv run python -m mastermind.fallout3 --study       # the Fallout tables, about four minutes
uv run python -m mastermind.fallout3 --published   # three published Fallout 4 screens, about half a minute
uv run python -m mastermind.first_guess            # compares two rules for the first guess
uv run python -m mastermind.figures                # redraws the figures
```

| File | Contents |
|---|---|
| `mastermind.py` | The codemaker's reply, `score`, which everything else uses |
| `play.py` | The terminal game |
| `strategies.py` | Turns each simple rule into a guess tree and plays it against every code |
| `optimal.py` | The best strategies, by exhaustive search |
| `results/optimal.json` | The two best strategies and their totals |
| `fallout3.py` | The Fallout helper and study |

## Data

| Source | What | License | Committed |
|---|---|---|---|
| ENABLE (`boggle/enable1.txt`) | the word list the screens are drawn from | public domain | yes, in `boggle/` |
| Math Goes Pop (2016) | three Fallout 4 screens and their results | not stated | the screens' words, in `fallout3.py` (`FALLOUT4_SCREENS`) |
| Fallout wiki and GECK wiki | word lengths, word counts, the four-attempt rule | read, not copied | no |
| wordfreq 3.1.1, R. Speer, using SUBTLEX and other corpora | common-word cutoff for archived M1 | code Apache 2.0; data CC BY-SA 4.0, with SUBTLEX attribution | aggregate histograms and one example screen; no frequency table or filtered pool |
