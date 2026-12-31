# Hacking Fallout terminals in detail

The [Mastermind page](../README.md#hack-a-fallout-terminal) has the helper and the short answer. This page gives the model, every table and the checks.

## Rules as modeled

- **Fallout 3 terminals.** A locked terminal shows a screen of words of one length, and one of them is the password. Each guess must be a word on the screen. The terminal replies with the likeness: how many letters are right and in the right place. Four wrong guesses lock the terminal ([Fallout wiki, Hacking](https://fallout.fandom.com/wiki/Hacking)). This is Mastermind with a short list of possible codes, so the strategies apply unchanged. A guess may be any word on the screen, including one already ruled out, since it can still split the remaining candidates.
- **Outside this model.** The [official Fallout 3 manual](https://images.fallout.wiki/b/b3/Fallout_3_Manual.pdf), under “Hacking,” says exiting and reentering resets both the password and the attempts. Bracket bonuses can remove a dud or restore attempts. The Computer Whiz perk allows another hack after lockout. The study counts success on one screen using word guesses alone. It gives no estimate of the time or eventual success rate when players use these other actions.

## Results

| Result | Value | How it is known |
|---|---|---|
| Fallout 3, 20-word Very Easy screens: best possible within four attempts | 92.5% ± 0.4 | simulated, 1,000 screens (seed 3), exact on each screen; normal 95% interval |
| Same, expected size | 88.1% ± 0.5 | same |
| Same, random consistent guessing | 67.8% ± 0.4 | same |
| From Average level up: minimax and expected size against the best possible | within 0.05 points | same |
| Three published Fallout 4 screens | expected size and "closest word" reproduce Math Goes Pop's table exactly | exact |

## How well do these strategies solve one terminal screen?

On large screens of short words, the best play cracks 92.5% within four attempts; minimax and expected size fall 5.0 and 4.4 points short of it. From Average level up they come within 0.05 points.

What the sources say about the screens:

- Word length depends on the terminal's level: 4–5 letters for Very Easy, 6–8 for Easy, 9–10 for Average, 11–12 for Hard and 13–15 for Very Hard (Fallout wiki).
- The number of words depends on the player's Science skill. The [GECK wiki's formula](https://geckwiki.com/index.php?title=Hacking_Word_Count) gives 20 words when Science equals the lock's level (0, 25, 50 or 75 from Very Easy to Hard) and 5 at Science 100. The Fallout wiki lists 15 as the Science needed for Very Easy, where the formula gives 17.75. At Very Hard it gives 12.5 words whatever the Science. The wiki does not say how 12.5 is rounded.
- None of the sources consulted say how the words are chosen, or whether duds are chosen to share letters with the password. The three Fallout 4 screens published by Math Goes Pop are somewhat more alike than random ENABLE screens of the same size. Their mean likeness is 0.49, 0.85 and 0.79, against 0.44, 0.54 and 0.64 for ENABLE, and 32%, 2.5% and 18% of 1,000 ENABLE screens are as alike. Three screens from a later game settle nothing.

Word lists from the game are not available. The study therefore draws each screen from the ENABLE list in `boggle/enable1.txt`, with a seeded generator, at a length chosen uniformly from the level's lengths. The password is uniform over the screen. On each screen, every strategy is played against every password, so each screen's numbers are exact. Across screens they are simulated: 1,000 screens per row, seed 3, with a normal 95% interval. "Best possible" is the most passwords that any strategy can crack within four attempts, found by exhaustive search on each screen. "Random" guesses a candidate uniformly at random; its chance is computed exactly, not simulated. "Common" is the hand rule of guessing the candidate with the most letters in place, summed over the other candidates (the "closest word" of Math Goes Pop).

On Very Easy screens with five words, even a random guesser wins 99.3% of the time. Give it twenty words and its chance drops to 67.8%. Can a better strategy win back those games?

**Very Easy** · Percentage solved within four attempts

| Strategy | 5 words | 20 words |
| --- | ---: | ---: |
| Most parts | 99.7 ± 0.1 | 79.5 ± 0.6 |
| Expected size | 99.7 ± 0.1 | 88.1 ± 0.5 |
| Entropy | 99.7 ± 0.1 | 86.9 ± 0.5 |
| Minimax | 99.7 ± 0.1 | 87.6 ± 0.5 |
| Common | 99.6 ± 0.2 | 85.1 ± 0.5 |
| Random | 99.3 ± 0.1 | 67.8 ± 0.4 |
| Best possible | 99.7 ± 0.1 | 92.5 ± 0.4 |

<details>
<summary>Easy through Very Hard</summary>

Percentage solved within four attempts. Easy, Average and Hard have 20 words each. Very Hard has 13.

| Strategy | Easy | Average |
| --- | ---: | ---: |
| Most parts | 93.7 ± 0.4 | 98.5 ± 0.2 |
| Expected size | 98.1 ± 0.2 | 99.95 |
| Entropy | 97.7 ± 0.2 | 99.85 |
| Minimax | 98.4 ± 0.2 | 99.95 |
| Common | 93.5 ± 0.3 | 96.8 ± 0.2 |
| Random | 82.9 ± 0.3 | 91.2 ± 0.2 |
| Best possible | 99.78 ± 0.07 | 100 |

| Strategy | Hard | Very Hard |
| --- | ---: | ---: |
| Most parts | 99.64 | 100 |
| Expected size | 99.99 | 100 |
| Entropy | 99.98 | 100 |
| Minimax | 100.00 | 100 |
| Common | 97.9 ± 0.2 | 99.6 ± 0.1 |
| Random | 94.7 ± 0.1 | 99.13 |
| Best possible | 100 | 100 |

</details>

Intervals under 0.1 points are left out. "100" means every password on every sampled screen was cracked; "100.00" is a rounded figure. `--study` also prints the rows for 10 and 15 words, and for 12 words at Very Hard. Their figures fall between the ones shown.

- Short words make the game hard. On 20-word Very Easy screens, no strategy can always win on 72% of the screens. The hardest screen found was PUSH WHIT YUPS FRAG MEWL BOTS AMPS JAUK GONE KILN. Forty of its 45 pairs have likeness 0, and the best play cracks 7 of its 10 passwords. Even five words can defeat every strategy, as on 1.3% of five-word Very Easy screens. One way is for every pair to have the same likeness, so that each guess rules out only itself.
- From Average up, minimax and expected size come within 0.05 points of the best possible. They miss some password on at most 1.1% of the sampled screens, and the best possible misses none. On 20-word Very Easy screens they fall about five and four points short, respectively.
- Of the five heuristics above, most parts takes the fewest guesses on average in Mastermind. On a 20-word Very Easy screen it comes last among the four partition strategies. Expected size solves 8.6 percentage points more passwords. Even the best possible play solves only 92.5%.
- With no attempt limit, minimax and expected size never needed more than 7 guesses on any sampled screen. Most parts needed up to 9.

**The first guess matters less than the later ones.** Take a player who uses a rule for the first guess and then makes the best guess every time. On the screens with the most words at each level (5,000 screens), the minimax rule keeps 99.41% ± 0.05 of the best possible chance on average, and its first guess is an optimal one on 90.5% of screens. Expected size keeps 99.31% and common keeps 99.11%. A uniformly random first word keeps 96.91%.

## Does a more balanced first split help?

Minimax compares the largest reply groups. Break its ties by comparing the second largest, then the third, and so on. On 5,000 fresh ENABLE screens, this rule keeps 99.47% of the best possible chance, against 99.42% for minimax on those same screens. The paired improvement in success is 0.046 percentage points, with a normal 95% interval of 0.017 to 0.075 points. The gain comes mostly from Very Easy. Both players are allowed optimal play after their first guess.

The improvement is small and has exceptions. One screen offers these first guesses:

| Guess | Reply group sizes, largest first | Cracked from those groups | Total |
|---|---|---|---:|
| AGAS | 12, 7, 1 | 9 + 6 + 1 | 16 of 20 |
| WEEP | 12, 5, 2, 1 | 7 + 5 + 2 + 1 | 15 of 20 |

The new rule chooses WEEP, yet loses a password. Both largest groups have twelve words, but the remaining three guesses can crack nine in AGAS's group and only seven in WEEP's. The smaller groups gain one password, so the net loss is one. Group sizes omit how the surviving words compare with one another.

The [comparison and full screen](first-guess.md) give the seed, pilot choices and counts, including all 65 screens where the new rule loses. They also distinguish the fraction of the optimum retained from the actual chance of success. This answers the first-guess question for the sampled population. Generalizing to the game's screens still requires knowing how it selects the words.

## Does the word list change the answer?

The archived [M1 experiment](../../experiments/plans/M1.md) compared 5,000 simulated 20-word Very Easy screens from ENABLE with 5,000 from its common-word subset. Common meant a wordfreq 3.1.1 English Zipf frequency of at least 3.0. Seeds were 31 and 32 respectively. The password was uniform over each screen; optimal play was scored against every password within four attempts.

| Word pool | Passwords cracked by optimal play | Normal 95% half-width |
|---|---:|---:|
| ENABLE | 92.85% | 0.18 points |
| Common words, Zipf ≥ 3.0 | 93.94% | 0.16 points |

The difference is 1.09 percentage points, with a 95% bootstrap interval of 0.85 to 1.33 points over screens. Common words made these simulated screens easier. The game’s own word pool remains unknown. At frequency cuts 2.5 and 3.5, the gains were 0.93 and 1.90 points, so the choice of cut also matters.

The evidence comes from commit `3e973068afe0a4853ec3cb5266e37985d7055aa6`, preserved on `github/runs/m1`. [`results/m1-primary-evidence.json`](m1-primary-evidence.json) keeps the four primary histograms, settings and source hashes. [`m1_check.py`](../m1_check.py) recomputes their means and intervals without loading wordfreq or drawing new screens. It writes [`results/m1-primary.json`](m1-primary.json). The saved rerun puts the upper endpoint at 1.333 points. The original experiment and the Linux CI rerun gave 1.331. All three round to 1.33 points. A test also replays the archived ten-word screen FLAG PILL CHEF BORA SECS RUDD DRUG GREY ECHO HASH and confirms that optimal play cracks only six passwords.

There is a qualification to the planned analysis. The archive reports that 17 of 126 ENABLE replication cells fell outside nominal 95% bands, triggering the plan's instruction to check the code before reading common-word results. It also reports exact reproduction of all 42 printed seed-3 cells. The retained histograms verify the primary arithmetic; they do not establish the order in which that gate was handled. Treat this as recovered simulation evidence with that procedural limit. The game's word-selection process and whether duds are chosen to resemble the password remain unknown.

## How the results are checked

- **Fallout screens.** The tests compare the exhaustive search with a brute force without memoization or shortcuts. They do this on all 126 five-word screens drawn from nine words, at one to four attempts, and on 40 sampled screens. On the same 126 screens, the exact chance of random guessing matches an enumeration of every sequence of choices.
- **Published Fallout 4 screens.** On the three screens of [Math Goes Pop (2016)](https://www.mathgoespop.com/2016/04/fallout-4-math-part-2.html), expected size and common reproduce their table exactly:
  - expected size ("most expected eliminations") wins 100% on each screen, with 2.75, 2.58 and 2.58 guesses on average;
  - common ("closest word") wins 91.67%, 100% and 100%, with 2.92, 2.58 and 2.58 guesses on average. Their simulated random guessing, 1.2 million games per screen, won 92.79%, 96.21% and 97.93%. The exact values here are 92.78%, 96.19% and 97.96%.
- **Their random screens.** They also scored random twelve-word screens of 5, 6 and 7 letters, from a word list they do not name. On 1,000 ENABLE screens of each length, the results here are within about half a point of theirs:
  - expected size cracks 98.0%, 99.3% and 99.8%, where they report 97.50%, 98.94% and 99.57%;
  - common cracks 96.2%, 97.4% and 98.1%, where they report 96.04%, 97.42% and 98.18%;
  - random guessing cracks 86.4%, 90.7% and 93.7%, where they report 85.92%, 90.64% and 93.67%.

CI runs the tests. The four-minute study does not run in CI.
