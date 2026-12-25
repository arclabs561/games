# Erase

<!-- shared:summary -->

You hold **1, 2, 3, 4, 7, 8, 9**. The center shows **6, 7, 8, 9**. Two cards in your hand that make ten both come out. A center card can make ten with one of yours, but only yours comes out. The center card stays for anyone to use again. The player with fewer cards left wins.

Play your 1. Both nines make ten with it. Should you use your own 9 or the one in the center?

Use your own. Then take 2 + 8 and 3 + 7, and let the center 6 erase your 4. Nothing is left. Use the center 9 instead and your own 9 is stranded, because it needed your only 1. Take every center match first and you finish holding 7, 8 and 9.

**Take pairs from your hand before using the center.** No other order of play leaves fewer cards, whatever the deal ([why](classroom.md#why-hand-pairs-first-minimizes-the-score)). The center cards are what make this a choice. Without them, as in the original version of the game, every order of pairing leaves you the same cards.

**When does it matter?** Look for a ten in your own hand whose twin is on the table: you hold 1 and 9, and the center shows a 9 but no 1, or a 1 but no 9. That happens in 45.81% of hands. In all the others, any order leaves the same number of cards.

How much is the rule worth? Play the same five deals twice against someone who takes hand pairs first and misses nothing. Play once in the way shown, then again as well as they do.

| How you play | Cards left per hand | Matches that go better the second time |
|---|---:|---:|
| Hand pairs first | 2.71 | — |
| Any legal pair, at random | 2.94 | 17.09% |
| Every center match first | 3.25 | 31.01% |
| Hand pairs first, but never spotting 3 + 7, even with the center | 3.50 | 37.85% |

**Missing one pair of different numbers costs more than the worst order of play.** Any of 0 + 10, 1 + 9, 2 + 8, 3 + 7 and 4 + 6 costs the same. So learn to spot the tens first, and then which one to take.

The first three players keep going until no pair is left. No order of play leaves more cards than taking center matches first, so 31.01% is the most the rule can gain for anyone who finds every pair. These are [exact counts](classroom.md#which-matches-does-the-rule-change) for made-up players. We have no records of children playing.

Erase is Game 9 in *Math Fact Fluency* by Jennifer Bay-Williams and Gina Kling, written for classrooms. We analyze the companion instructions, which add the four center cards and score the number of cards left. The original teacher page uses seven dice or cards and scores the sum left.

Clearing every card is a different question. Even with perfect play, 96.02% of deals under the printed rules leave cards behind. Let any number of hand cards add to 10, with at most one center card at a time, and that share drops to 71.10%. With no limit on center cards it is 65.08%. A lower rate alone cannot tell us which version makes a better classroom game.

Now allow subtraction and multiplication too. A zero can take any spare cards with it: multiply them by zero and add the result to your 10. Counting every deal under these rules leaves only 12,362,536 stuck deals out of 2,530,881,913,560, about one in 204,722. Every other deal can be cleared in one group.

<!-- /shared -->

![Two deals of seven hand cards and four center cards. The first, hand 4 4 5 5 6 8 9 with center 1 5 7 8, clears, with its groups that make 10 listed beside it. The second, hand 0 4 4 4 8 8 8 with center 0 3 7 9, cannot be cleared.](figures/deals.svg)

*Two deals under the puzzle version, with +, − and ×, and what `erase.py` finds for them. The shaded center cards can be used again.*

[Should I take the obvious pair?](classroom.md) explains the strategy, the five-round
comparison, and what changes when more arithmetic is allowed. The [proof notes](proof-notes.md)
show why some deals can never clear.

[Paper](paper/erase.pdf) · [Phone edition](paper/erase-phone.pdf) · [Earlier editions and changelog](https://docs.google.com/document/d/1VdsI4VDYDi-eOqQqQE0bXnzDgYPOyanYno4YNuDiPMU)

## Rules as modeled

<!-- shared:rules -->

- **Deck.** Four of each value from 0 to 10, 44 cards. The sheet says only "0-10 deck of cards." The original teacher page allows playing cards with aces as 1 and queens as 0, which gives four of each. We also count a deck of 1 to 10.<!--raw-typst  See @prop-oneten.-->
- **Players.** Two to four. The sheet sets no order of play. Nobody can take your cards or use up a center card, so the order does not matter.
- **Deal.** Each player gets seven cards. Four more go face up in the middle as *center cards*, shared by everyone.
- **Erase.** Two of your own cards that make 10 are both erased. One of your cards and a center card that make 10 erase only your card. The center card stays, and anyone may use it again. A 10 needs a 0.
- **Score.** The number of cards you have left. After five rounds the lowest total wins. We reshuffle all the cards for each round. The sheet says only to deal new ones.

<!-- /shared -->

<!-- shared:reading -->

The sheet lists a variation: "Players may use more than 2 cards to make a 10." It does not say which operations are allowed, or how many center cards a ten may use. The sheet files Erase under addition and subtraction facts, and the authors' teacher page calls it a strategy game for addition, so adding (and perhaps subtracting) is the likely intent. The results here are mainly for a puzzle version that allows +, − and × but only one center card at a time.<!--raw-typst  @tab-readings compares the others.--> A move is then: choose some of your cards, with or without one center card, that make 10 when combined with +, − and ×, each card used once. Your cards in it are erased, and the center card stays. Such a set of two or more cards is called a *group*.

<!-- /shared -->

## Results

All results are exact. A deal is *stuck* when no way of playing erases all seven of your cards. Under the printed rules you can usually still erase some of them. With +, − and ×, a stuck deal lets you erase none.

A row that names no version of the rules is for the puzzle version, with +, − and × and at most one center card in a group. The *theorem on big hands* says that seven or more nonzero cards always make 10 together, apart from two kinds of hand that never do and one odd exception. The two kinds are hands of 3s, 6s and 9s, and hands of 4s and 8s with at most one odd card. The exception is 1 6 6 7 7 7 7. The last four rows are about other targets and other games.

<!-- shared:results -->

| Result | Value | How it is known |
|---|---|---|
| Deals stuck under the printed rules (pairs that sum to 10) | 96.02% | proved by hand<!--raw-typst  (@prop-pairs)-->, then counted over every deal (`count.py --pairs`) |
| Hands where the order of pairing can change your score, under the printed rules | 45.81% | exact count (`printed_choices.py`) |
| Deals stuck with addition only | 71.10% | exact count (`count.py --addition`) |
| The same, with any number of center cards in a group | 65.08% | exact count (`exact_variants.py`) |
| **Deals stuck with +, − and ×** | **12,362,536 of 2,530,881,913,560, about 1 in 204,722** | brute-force count (`count.py`); the classification<!--raw-typst  (@thm-class)--> is proved using the theorem on big hands |
| Groups needed to clear a deal | one: the whole hand plus at most one center card | proved<!--raw-typst  (@thm-single)--> using the theorem on big hands<!--raw-typst  (@thm-big)-->, which is proved by hand<!--raw-typst  (@app-seven)--> and checked on all 10,855 seven-card hands |
| Stuck hands without a 0 | caught by a remainder argument, mod 3 or mod 4 | proved<!--raw-typst  (@thm-class)--> using the theorem on big hands |
| Cards 1 to 10 only (40 cards) | 51,840 of 762,894,475,200 deals stuck, about 1 in 14.7 million | brute-force count (`count.py --no-zero`), and proved<!--raw-typst  (@prop-oneten)--> using the theorem on big hands |
| With the four kings as wild cards | 12,362,536 of 7,456,416,121,440 deals stuck, about 1 in 603,146 | proved by hand: a deal with a wild card clears in one group<!--raw-typst  (@prop-wild)--> |
| Deals stuck with addition and subtraction | 101,040,164,560 of 2,530,881,913,560 | exact over all hand partitions and centers |
| With +, − and ×, how many of the 2,530,869,551,024 solvable deals does each habit lose? | Best hand pair if possible, 1,025,994,696. All hand pairs, 103,393,546,540. All hand pairs then all center matches, 606,004,356,804. | Exact counts with optimal play afterward. Each count includes the preceding losses.<!--raw-typst  See @sec-play.--> |
| Solvable deals that need brackets | 17,592 with zeros, 0 without | full arithmetic compared with running totals on every deal |
| Targets 1 to 30: the hand size from which every hand that cannot make t is blocked by a remainder | 7, 8 or 9; 8 for 20 of the targets | verified through 40 cards, with independent base counts and expression certificates through 11<!--raw-typst  (@sec-targets)--> |
| First target with whole-hand threshold ten | 131 | exhaustive check from target 1 through 131; one nine-card exception |
| Countdown problems with an exact solution | 10,858,746 of 11,905,457 (91.21%) | recomputed; agrees with Alliot (2015)<!--raw-typst  (@sec-relatives)--> |
| 24 game hands that make 24 | 1,362 of 1,820 | exact, checked against a brute-force listing; agrees with published counts<!--raw-typst  (@sec-relatives)--> |

<!-- /shared -->

## How the results are checked

<!-- shared:checks -->

- The remainder arguments, zero trick and induction on hand size have hand proofs. The induction reduces the big-hands theorem<!--raw-typst  (@thm-big)--> to seven cards, and a case proof<!--raw-typst  (@app-seven)--> settles those. `hand_constructions.py` follows that proof on all 10,855 seven-card hands and stops if a hand fits no case. One hand is an exception, proved impossible by hand. As a separate check, `make_certs.py` searches for its own expressions and retains 32,939 of them across seven and eight cards. A separate parser in `verify_certs.py` checks both sets. `smt/statespace.py` checks the exceptional hand cannot make ten with all seven cards.
- `count.py` and `exact_play.py` independently count stuck deals under the printed rules, with addition, and with full arithmetic. The latter also scores running totals, capped group sizes and three ways of taking pairs on every legal hand and center. It checks the physical deal weights against the deck totals. `printed_choices.py` counts the hands where order matters and what a missed pair costs; tests repeat both by searching every order of play on dealt cards. `simulate.py` preserves five seeded comparisons.
- `exact_variants.py` counts the hand-size and division rows, checks each congruence shape against its residue test, and produces the list of missed hands. `smt/z3_lemmas.py` checks the arithmetic in the lemmas on silent cards, the zero trick and signs. The reduction to seven cards is replayed on every eligible eight-card hand and on 25 random hands of each size from eight to forty. `smt/z3_programs.py` checks the ten impossible six-card hands.
- For targets 1–30, `verify_targets.py` independently evaluates the original expression certificates through eleven cards. The C++20 counter in `deck_targets.cpp` reproduces those rows, then checks targets 1–131 through all 40 cards. Every larger hand either inherits a construction or has a modular obstruction.
- `report.py` writes the computed tables to `results.json`. CI regenerates the base witnesses and the quick table sections, runs the tests and lemma checks, and rebuilds the print and phone PDFs. The README’s Usage section has the commands that generate and verify the certificates for thirty targets.

<!-- /shared -->

## Data

The code uses no data files, and no third-party data is committed. The published counts it is compared with are listed under Sources. The one third-party file in the folder is a font subset for the paper.

| Source | What | License | Committed |
|---|---|---|---|
| Noto Serif CJK JP, katakana only | one word in the paper's sources | SIL Open Font License (`paper/fonts/OFL.txt`) | yes |

## Sources

- J. Bay-Williams and G. Kling, *Math Fact Fluency* (ASCD, 2019), Game 9. The [companion instructions](https://kcm.nku.edu/mathfactfluency/docs/Games/en-new/Game9-InstructionPage-Erase.pdf) add center cards and change the score. The [teacher page](https://kcm.nku.edu/mathfactfluency/docs/Games/en/MathFactFluency-Game%209-Erase-teacher.pdf) gives the original version and its teaching aims.
- J.-M. Alliot, ["The (Final) Countdown"](https://arxiv.org/abs/1502.05450) (2015), Section 4.1.1, Table 2: the Countdown counts reproduced in the paper.
- [4nums.com](https://www.4nums.com/24_game/facts/), [gottfriedville.net](https://gottfriedville.net/games/24/index.shtml) and [puzzletip.com](https://puzzletip.com/24-game-solver/): the 24-game counts for cards 1 to 13 reproduced in the paper. [boergens.de](http://www.boergens.de/make24/trivia/) and [monkeywrench](https://www.wheels.org/monkeywrench/?p=636): the counts for cards 1 to 9 and 1 to 10.
- The impossible Make 10 puzzles are listed on the Japanese Wikipedia page [テンパズル](https://ja.wikipedia.org/wiki/%E3%83%86%E3%83%B3%E3%83%91%E3%82%BA%E3%83%AB).

The paper gives the full references.

## Open questions

<!-- shared:open -->

- Which tens do children miss, and how often? Never spotting one pair of different numbers costs 0.79 cards a hand, more than any order of play. That figure is for a made-up player who always misses the same pair. We have no records of real games.
- Can the other targets be done by hand? The appendix proves the theorem on big hands for target 10. For the other targets from 1 to 131, only a computer has checked the hand sizes in the results table.

<!-- /shared -->

## Usage

The counters use the Python standard library. The whole-deck study also needs a C++20 compiler named `c++`. The z3 checks and paper build declare their dependencies inline (PEP 723) and run with `uv run`. Their lock files (`*.py.lock`) pin the versions that produced the paper: z3-solver 5.4.1.0 and typst 0.15.2. Times are from one run on one machine.

```bash
python3 erase/erase.py 4 4 6 9 5 8 5 --center 7 5 1 8   # prints one group per line
python3 erase/erase.py 0 4 4 4 8 8 8 --center 0 3 7 9   # prints "cannot be cleared"
python3 erase/count.py          # 12362536 2530881913560 1 in 204,722 (about 35 s)
python3 erase/count.py --pairs  # 2430260556960 2530881913560 96.02% (a second)
python3 erase/count.py --addition   # 1799426861128 2530881913560 71.10% (about 2 min)
python3 erase/count.py --alone  # 42060 38320568 1 in 911: hands with no center cards (about 10 s)
python3 erase/printed_match.py  # match results for the printed rules, written to printed_match.json
python3 erase/printed_check.py  # the same matches with dealt cards, 50,000 of them
python3 erase/printed_scores.py # mean cards left for three ways of playing
python3 erase/printed_choices.py # hands where order matters, and the cost of a missed pair
python3 erase/hand_constructions.py  # the seven-card proof, on every hand (a few seconds)
python3 erase/make_certs.py     # seven-card base and eight-card cross-check
python3 -O erase/verify_certs.py  # all 32,939 cases certified
python3 erase/simulate.py       # seeded comparison runs, 30,000 deals each (about 4 min)
python3 erase/report.py exact_play variants make_ten hand_features  # rule variants and source tables
python3 erase/report.py whole_deck  # targets 1–131, all 40 cards
python3 erase/targets.py --max 11 --certs   # targets 1 to 30 (about an hour)
python3 -O erase/verify_targets.py  # 7,682,542 expressions and 23,648 blocked hands across 30 targets
python3 erase/countdown.py      # Alliot's Countdown counts (about 3 min)
python3 erase/twenty_four.py    # 24-game counts for three division rules (about 10 s)
python3 erase/twenty_four.py 3 3 8 8   # one expression per rule, or "none"
python3 erase/twenty_four.py --check   # adds a brute-force check of every hand (about 2 min)
python3 erase/figures.py        # the figure in figures/ (under a second)
python3 erase/report.py deals countdown   # rewrites these sections of results.json; no names: all (over an hour)
uv run tools/sync_docs.py erase # fills the README's shared sections from docs/ and results.json

uv run erase/smt/z3_lemmas.py       # a few seconds
uv run erase/smt/z3_programs.py     # about 2.5 min
python3 erase/smt/statespace.py
```

Build the paper with `typst compile --root . --ignore-system-fonts --font-path erase/paper/fonts erase/paper/erase.typ`; add `--input edition=phone` for the phone edition, or `--features html --format html` for a web page. `paper/fonts/` holds the katakana of Noto Serif CJK JP (SIL Open Font License, `OFL.txt`), for one word in the sources. If the Typst package registry is unreachable, `uv run tools/typst_vendor.py erase/paper/erase.typ` fetches the same packages from the registry's GitHub repository and compiles with the `typst` Python package (`--all` builds all three editions).

## Files

| File | Contents |
|---|---|
| `erase.py` | Solver: target-directed search for an expression, and the hand-clearing search |
| `count.py` | Brute-force count of stuck deals; also the counts under the printed rules, with addition only, and with no center cards |
| `printed_match.py`, `printed_match.json` | Two-player matches under the printed rules: exact results, and how many change with the hand-pairs rule |
| `printed_scores.py`, `printed_check.py` | Mean cards left for each way of playing, and a check with dealt cards |
| `printed_choices.py` | Hands where the order of pairing matters, and what a player who misses one pair of numbers loses |
| `classroom.md`, `proof-notes.md` | How to play and teach it; why some deals can never clear |
| `make_certs.py` | Writes the certificates for the theorem on big hands (`certificates.jsonl.gz`, generated locally) |
| `verify_certs.py` | Independent checker for the certificates |
| `hand_constructions.py` | The hand proof for seven cards, followed case by case and checked by `verify_certs.py` |
| `exact_play.py`, `exact_variants.py` | Count legal moves and partitions, division, hand sizes and congruence shapes, with physical deal weights |
| `deck_study.py`, `deck_targets.cpp` | Verify thresholds through forty cards and compare the base with the published target table |
| `simulate.py` | Seeded simulations: addition only, + and −, pairs first, small groups, no brackets |
| `targets.py` | Thresholds for the targets 1 to 30, and certificates for them (`targets_certs.jsonl.gz`, not committed) |
| `verify_targets.py` | Independent checker for those certificates |
| `countdown.py` | Countdown numbers round: Alliot's counts of solvable problems, with a second method |
| `twenty_four.py` | The 24 game: exact counts under three division rules, with a brute-force check |
| `report.py`, `results.json` | Computed tables used by the paper and README; `results.json` is what `report.py` writes |
| `docs/` | The sections the README and the paper share, with placeholders for the numbers in `results.json` |
| `smt/` | z3 checks of the lemmas and of the impossible cases, plus a state-space search |
| `paper/` | Typst source, print and phone PDFs, and the font for one word |
| `figures.py`, `figures/` | This README's figure, as SVG; a test checks it is current |
