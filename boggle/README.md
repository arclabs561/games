# Common Words in Boggle

Found **TEA**? Check whether its T and A cubes touch, including diagonally. If they do, the same three cubes spell **EAT** and **ATE**. If they do not, both rearrangements fail on those cubes. Other copies of the letters may still supply them elsewhere.

[Paper](https://github.com/arclabs561/games/releases/latest/download/boggle.pdf) · [Phone edition](https://github.com/arclabs561/games/releases/latest/download/boggle-phone.pdf)

The [notebook](boggle.ipynb) follows [Common on the board, rare in English](https://attobop.net/posts/boggle-words/). It compares word frequencies and explains which paths the cubes permit. Turning those counts into words worth memorizing needs timed measurements of what players find.

![A 4 by 4 Boggle board, I H R E / T Y V L / R A S E / O M N S, with the word "traveler" traced through eight of its cubes.](figures/random-board.svg)

*One shake of the cubes (seed 0), drawn by `figures.py`. The line traces "traveler", the longest of its 183 words.*

The official rules are in Hasbro's [Boggle instructions (PDF)](https://www.hasbro.com/common/instruct/boggle.pdf). Sixteen cubes are shaken into a 4 by 4 grid. A word is a path through neighboring cubes, at least three letters long, that uses no cube twice; the `Qu` face counts as two letters on one cube.

Put **Qu, I, T** in a row and you can spell *quit* with three cubes. The 2016 notebook missed it, along with every other Q word. The current search handles Qu as one face and counts both letters.

## Results

Unless a line says it is simulated, the number is exact. The simulated ones come from 15,000 boards drawn from one generator seeded with 20161126, as in the post, and the notebook gives their 95% intervals.

| Result | How it is known |
|---|---|
| "toe" is the most likely word in `enable1.txt`, with chance 19.096567% under uniform placement and fair independent face rolls. | Exact probability; every other word is counted or bounded below it |
| A board holds 97.8 words and 140 points on average; the best of the 15,000 boards scores 969. | Simulated |
| Of the 172,723 different words of three or more letters in `enable1.txt`, 160,719 can appear on some board with these cubes and 12,004 cannot. | Exact, by matching faces to cubes; a board is built for every possible word |
| Of the 131,552 words that no sampled board showed, 12,004 are impossible and 119,548 are possible but rare. | Exact split of a simulated set |
| With the classic cubes, 169,378 of the same words are possible and 3,345 are not. | Exact |
| `perslatgsineters`, the best board for ENABLE2K (Vanderkam, 2025), scores 3,623 points from 1,044 words with `enable1.txt` and 3,625 from 1,045 with ENABLE2K, as he reports. The extra word is *tenge*. | Exact |
| A shake of the new cubes shows that board, in some orientation, with chance 8 × 1,054,080 / (16! × 6<sup>16</sup>), about 1 in 7.0 × 10<sup>18</sup>. With the classic cubes it is 8 × 221,616 / (16! × 6<sup>16</sup>), about 1 in 3.3 × 10<sup>19</sup>. | Exact, as a permanent of face counts (Ryser's formula) |
| Replacing one cube by a blank costs from 28 to 45 points on average. The two largest means cannot be ordered by simultaneous paired intervals; the Qu cube has the lowest mean. | Simulated; all 120 comparisons, Bonferroni-adjusted normal intervals |
| [Norvig's three boards](https://github.com/norvig/pytudes/blob/main/ipynb/Boggle.ipynb) score as he reports: 449 points from 252 words, 245 from 125, and Boyan's 5 by 5 board 10,112 from 2,290. | Exact; agrees with a cited source |
| Each of the 625 boards one square away from Boyan's scores less; the best of them 10,046. So the board is a strict local maximum for one-square changes. | Exact, every case |
| With Big Boggle's minimum of four letters, Boyan's board scores 9,968 from 2,146 words. | Exact |
| Hill climbing as Norvig describes it, from the board above with seed 1, reaches 3,102 points after 1,000 changes, against 3,623 for the best board. | One seeded run |
| No swap of two squares improves Boyan's board either: 21 of the 300 pairs show the same letter, so swapping them leaves the board unchanged. No swap scores more. | Exact, every case |
| The best 5 by 5 board found, `ligdrmanesietildsracsepes`, scores 10,397 points from 2,338 words. 269 of 1,920 searches ended on it (14.0%, 12.5% to 15.6%), and none ended higher. | Best found, not optimal: 1,920 searches, seeds listed in `results/best-5x5.json` |
| That board is Vanderkam's best 5 by 5 board for ENABLE2K, where he reports 10,406 points from 2,344 words; both counts are reproduced here. The second-best board found, at 10,383, is the board Adamovsky's DeepSearch reports as best for TWL06. | Exact scores; agree with cited sources |

**Which words are possible.** A word is possible if some shake of the cubes shows it along some path. Split it into faces, with "qu" as one face; a q followed by any other letter cannot be spelled. If each face can be given a different cube that carries it, lay those cubes along the path that runs through all 16 slots row by row, turning at each end. Each slot on that path neighbors the one before, so the word reads along it. If no such choice exists, no board shows the word. So only the matching of faces to cubes matters, not where the cubes land. When there is no matching, Hall's theorem gives a reason: some set of faces is needed more often than there are cubes carrying any of them. With the new cubes, 2,313 words are too long (more than 16 faces), 2,050 need two b's (only A B B J O O has a b), and 1,940 need two f's. The new set puts its only F and only K on one cube, so no word with an f and a k appears; the classic set has each of them on two cubes.

### Can CUP and CAKE share their dice?

On the New Boggle dice, CUP and CAKE can appear together. Find them on this board. Can you continue from the P straight into CAKE?

```text
D U P E
A C T S
L A K E
T E A S
```

Every step works, but you return to the C. Could another shake give you a second C to use instead? You need C, C, P and K from three dice. On *every* board containing both words, they must share the C.

![A table matches the two Cs, P and K in CUPCAKE with the dice ACHOPS, AFFKPS and CIMOTU. Each die can supply at most one letter. Four columns cannot be covered by three rows.](figures/cupcake.svg)

*Choose one shaded cell in each column without using a row twice. Every three columns can be covered. All four cannot. On the classic dice CUPCAKE can be spelled. The [notebook](boggle.ipynb) checks both readings. In [Hanabi](../hanabi/README.md#what-can-you-deduce-without-a-hint), the same supply argument rules out cards from hidden slots.*

The tests compare `possible` with a search over every choice of cubes on random small sets, check each reason against the cube counts, and check on a sample of words that the board `witness_board` builds can be rolled and that the solver finds the word on it. A run over every possible word, for both cube sets and both word lists, found each one on its board.

## How can most words be missing while most appearances are familiar?

The notebook saw 41,171 of the 160,719 possible words. Freeze that vocabulary and roll 1,000 more boards from the same seeded generator. Those boards contain **723 appearances of unseen words**, representing **705 different words**. An average of 0.723 unseen words per board agrees with the incidence Good–Turing prediction of 0.735. A board-based approximate 95% interval for the mean is 0.629 to 0.817.

Yet **370 of the 1,000 boards have an unseen word**, about 37% (95% Wilson interval 34% to 40%). A small share of unfamiliar word appearances does not make unfamiliar boards equally rare. Words arrive together. The most extreme of these held-out boards has 23 unseen words, including PREMISE, PREMISES, PREMISS, PREMISSES, PRIMAGE and PRIMAGES.

```text
R G Qu Y
A S E  O
S M I  R
E S P  G
```

*This is board 346 of the 1,000, selected because it has the most unseen words. It is an extreme example. The full frequency table, board and word list are in [the record](results/unseen-notebook.json).*

Why does the prediction use the words seen once? Leave out one training board and ask how many of its words disappear from the remaining sample. Only words found on exactly that board count. Add those discoveries over all 15,000 possible omissions and the sum is exactly the 11,018 singleton words. Dividing gives 0.735 discoveries per omitted board. This identity tolerates words that always appear together. Under independent shakes, it estimates discovery after 14,999 training boards. Applying it after 15,000 is a one-board extrapolation, checked here against fresh boards.

The bias-corrected Chao2 calculation estimates 12,238 missing words. The known missing vocabulary is **119,548**. Chao2 estimates a lower bound on richness under uneven occurrence rates. Treating its output as a completed census would miss most of this tail. It carries sampling error, so a particular estimate can even exceed the true missing count. [Chao and Colwell (2017)](https://doi.org/10.2436/20.8080.02.49) explain that near-unbiased estimation needs similar detection probabilities among the rare species. Their derivation uses Cauchy–Schwarz, and its inequality can be loose. Good prediction of new appearances establishes no claim that the vocabulary is nearly complete.

The incidence sampling model comes from [Chao, Colwell, Lin and Gotelli (2009)](https://doi.org/10.1890/07-2147.1). The bias-corrected formula is given in §2.2 of [Pan, Chao and Foissner (2009)](https://pmc.ncbi.nlm.nih.gov/articles/PMC2899312/). Here a sample is a whole board and a species is a word found on that board.

Run `python -m boggle.unseen --notebook` to repeat this check. It reconstructs the notebook's 15,000 boards with seed 20161126, then tests the frozen vocabulary on the next 1,000. The normal interval uses variation between whole boards. It is approximate, and this is one training history. The earlier [three-seed check](results/unseen.json) uses 100 and 500 training boards and remains available. Neither study measures words people notice or opponents cancel.

## Is the highest-ranked cube really best?

Blank each cube in turn on the same board. EIOSST loses 1.35 more points than AAEEGN on average across the 15,000 boards, but a simultaneous interval for the difference runs from **−0.08 to +2.77**. Either can have the larger mean. Both outrank the other fourteen under this procedure. Even the estimated gap is less than 1% of an average board's available score. The original table's ordering was more precise than its evidence.

The [paired calculation](cube_values.py) uses the per-board differences and covers all 120 comparisons with Bonferroni-adjusted normal intervals with approximately 95% simultaneous confidence. This accounts for picking the apparent leaders after sorting the sample. It resolves 101 pairwise orders and gives each cube a range of possible ranks. The [notebook](boggle.ipynb) prints those ranges. These are large-sample intervals, not exact finite-sample bounds.

The Qu cube has the lowest mean, yet blanking it costs more than blanking EIOSST on 4,818 of those boards, about 32%. Means over shakes do not tell you which cube matters on a particular board. Nor do blanking costs measure what would happen if you replaced the die or changed its faces. The cubes work together. The sixteen losses sum to 595 points against a mean board score of 140 because a word disappears when *any* cube common to all its paths is blanked.

Run `python -m boggle.cube_values` to regenerate [the paired record](results/cube-values.json), using the notebook's seed 20161126. Tests check the recorded results and verify that adding the same difficulty change to both cubes on each board leaves every paired comparison unchanged.

## Which word is most likely?

**TOE** is the likeliest word to appear. With the New Boggle cubes, it appears with exact probability 3932205375797791 / 20591163668275200, about 19.096567%. The calculation assumes that all placements of the sixteen cubes are equally likely and each cube independently shows one of its six faces. These are the five most likely entries of at least three letters in this copy of `enable1.txt`.

| Word | Chance of appearing |
|---|---:|
| toe | 19.096567% |
| tee | 18.787487% |
| net | 17.842207% |
| ten | 17.842207% |
| tea | 17.671650% |

NET and TEN tie because a path can be read backward. TEA, ATE and EAT each have expected path count 272/945, but their chances of appearing are 17.671650%, 17.253557% and 16.712668%. Reordering the letters preserves the expectation over the 408 directed three-square paths, not the number of boards with at least one path. The notebook derives this distinction, and the exact fractions are in the result file. The simulated 19.1% for TOE, from 15,000 boards, agrees with the exact count.

### What should you check after finding TEA?

TEA already gives you the T–E and E–A links. EAT and ATE each need the remaining A–T link, so either both work on those cubes or neither does. A bend alone is not enough. In a T–E–A path running from top left through the center to bottom left of a 3 by 3 square, T and A are still too far apart.

A board can contain all three words without any triangle of T, E and A. Try this legal shake of the New Boggle cubes:

```text
W M O E
O E F V
A S T M
T A R N
```

TEA uses the A in the third row. ATE uses the bottom-row A. EAT ends on the bottom-left T. No single trio can spell all three. Repeated letters therefore matter when we count whole boards.

In the same 15,000 simulated boards, 2,691 contain TEA. Among those boards:

| Also present | Boards | Share, with 95% Wilson interval |
|---|---:|---:|
| EAT | 1,865 | 69.3% (67.5% to 71.0%) |
| ATE | 1,835 | 68.2% (66.4% to 69.9%) |
| Both | 1,757 | 65.3% (63.5% to 67.1%) |

The [calculation](anagrams.py) uses the notebook's seed, 20161126. Run `python -m boggle.anagrams` to rebuild [the counts](results/anagrams.json). These are opportunities on boards containing TEA. A player may be more likely to notice TEA on some of those boards than others.

In [his account of practicing Boggle](http://thebogglers.blogspot.com/2008/06/my-boggle-strategy-fwiw.html), Al describes learning chains of anagrams and extensions so that one word prompts the next. [scheibo's trainer](https://scheibo.github.io/boggle/about/) records anagrams, suffixes and subwords a player missed after finding related words. That suggests a more personal practice question. Which words do *you* overlook when a familiar word could remind you? The counts above supply possible words. Timed play and opponents' lists would tell us whether looking for them pays.

### Does a common word still help?

In a two-player round, writing TOE helps even if your opponent has it. If they missed it, you gain a point. If they wrote it, you deny them a point. Either way, adding TOE improves your margin by one point, with every other word held fixed.

Under the [1997 rules](<https://www.hasbro.com/common/instruct/Boggle_(1997).pdf>), both players cross off every shared word. You subtract the same total from both scores. You could skip that chore and still know who won the round and by how much. Keep it if you’re racing to a target score.

A third player changes this. Suppose A writes TEA, EAT and ATE, B writes SEA and SET, and C writes TEA and EAT. Each word is worth one point. Before crossing off, A leads with 3 against 2 and 2. Afterward, B wins with 2 against 1 and 0. All five words occur on the board above.

### Counting boards once

Fix the squares showing T and O. An E completes TOE if it neighbors an O that itself neighbors a T.

Suppose r squares are unoccupied and c of them complete TOE. Placing e copies of E succeeds in exactly

$$
\binom{r}{e}-\binom{r-c}{e}
$$

ways. This counts a board once even when several paths spell the word. Enumerate the 3<sup>16</sup> disjoint placements of T and O, then weight each letter total by how many face rolls produce it. Conditional on those totals, each placement of the letters is equally likely. Repeated letters need separate counts. For TEE, an E beside another E must neighbor a T. Qu remains one face.

**Bound every longer word.** All 972 three-letter entries are counted exactly. A longer word cannot be more likely than any of its consecutive three-face windows, even when that window is not a word. The least of those exact chances bounds 169,411 longer entries. The other 2,340 longer entries cannot fit on the board or contain a Q without its U. The largest bound is 17.253557%, for ATES and SETA, below TEA's exact chance. This establishes the top five across all 172,723 entries of at least three letters, while leaving the exact chances of longer words uncomputed.

`word_probability.py` writes the exact fractions and bounds to [`results/word-probabilities.json`](results/word-probabilities.json). Tests compare the counts with the word finder on every small board, enumerate every roll and placement of four two-faced dice, and regenerate the result file.

```bash
uv run --group boggle python -m boggle.word_probability
uv run --group boggle pytest tests/test_boggle_word_probability.py
```

## Word lists

`enable1.txt` is a copy of ENABLE, a public-domain list ("placed in the Public Domain for anyone to use as they see fit"). The notebook checks its SHA-256 digest. Copies called `enable1.txt` differ, so a reader comparing counts should use this file:

- It has 172,820 lines with CRLF endings and no final newline. Line 7,897 is "are", so "are" appears twice and "areole" is missing; there are 172,819 different words.
- It lacks "knickknack", "razzmatazz" and "razzmatazzes", which the copy in [dolph/dictionary](https://github.com/dolph/dictionary) (172,823 words) has, along with "areole".
- It matches, line for line, `ipynb/enable1.txt` in Peter Norvig's [pytudes](https://github.com/norvig/pytudes) (added in commit d9fb809, 2017), except that there line 7,897 is "areole", so that copy has 172,820 different words.
- [norvig.com/ngrams](https://norvig.com/ngrams/) lists its `enable1.txt` as "172,819 words" and 1.9 MB, which fits this file (1,916,143 bytes, 172,819 different words). Its bytes could not be fetched from here to compare, so where "are" replaced "areole" is not settled.

`enable2k.txt` is ENABLE2K (173,528 words, released in 2000, also public domain), byte for byte the copy in Dan Vanderkam's [hybrid-boggle](https://github.com/danvk/hybrid-boggle/blob/main/wordlists/enable2k.txt) (commit 0c53977). It has the same words as the copy in [BartMassey/wordlists](https://github.com/BartMassey/wordlists), whose README carries the original release notes. 802 words are only in ENABLE2K and 93 only in `enable1.txt`. Of its 173,432 words of three or more letters, 173,402 have every q followed by a u, the count of "Boggle OK" words in hybrid-boggle's word list notes; 161,361 can appear with the new cubes and 170,084 with the classic ones.

English word frequencies come from the `wordfreq` package (version 3.1.1, in the `boggle` dependency group).

## The cubes

`CUBES` is the "New Boggle" set and `CLASSIC_CUBES` the classic one, each from four listings that agree face for face: [bananagrammer.com](http://www.bananagrammer.com/2013/10/the-boggle-cube-redesign-and-its-effect.html) (2013), [luke-g.com](https://www.luke-g.com/boggle/dice.html), [robertgamble.net](http://www.robertgamble.net/2016/01/a-programmers-analysis-of-boggle.html) (2016) and Princeton's [BoggleBoard.java](https://coursera.cs.princeton.edu/algs4/assignments/boggle/files/BoggleBoard.java). No publisher document lists the faces, and the dates disagree: bananagrammer says the classic set was made from about 1976 to 1986 and the new one from 1987 to about 2008, Gamble says the new set is in games made in 1992 and since, and Princeton labels the two sets "1983" and "1992".

| Set | Cubes |
|---|---|
| Classic | AACIOT ABILTY ABJMOQu ACDEMP ACELRS ADENVZ AHMORS BIFORX DENOSW DKNOTU EEFHIY EGINTV EGKLUY EHINPS ELPSTU GILRUW |
| New | AAEEGN ABBJOO ACHOPS AFFKPS AOOTTW CIMOTU DEILRX DELRVY DISTTY EEGHNW EEINSU EHRTVW EIOSST ELRTTY HIMNQuU HLNNRZ |

## Norvig's Boggle and Inverse Boggle

Norvig's notebook (January 2020, read at commit 3b4c5dd) searches a board with a set of word prefixes where `board.py` uses a trie, and scores words with the same table. All three of his scores are reproduced, word count included. His `enable1.txt` has 172,724 words of three or more letters, one more than the copy here, because it has *areole* where this copy repeats *are*; none of his boards can spell *areole*. Boyan's board is from Justin Boyan's PhD thesis (Carnegie Mellon, 1998), found by a learned search over boards.

**Inverse Boggle** asks for the board with the highest score. Norvig changes one square at a time to a random letter and keeps changes that do not lower the score. His 500 changes from Boyan's board found nothing better. Here all 625 one-square changes to a letter were scored, and every one is worse, so this kind of climb cannot leave the board. The same holds for swaps.

## The best 5 by 5 board found

![The best 5 by 5 board found, L I G D R / M A N E S / I E T I L / D S R A C / S E P E S, with "interspecies" traced through twelve of its cubes.](figures/best-5x5.svg)

*The best 5 by 5 board found here, with one of its longest words. It scores 10,397 points from 2,338 words of `enable1.txt`.*

Searches from random boards find higher-scoring boards than Boyan's. `anneal.c` scores a board with the same trie walk as `board.get_words`, about 70 times faster; the tests compare the two on 63 boards. Each search starts from a board of random letters, drawn from Norvig's string of cube letters. It then makes 300,000 changes: one square set to a random letter, or two squares swapped. A change that lowers the score by d points is kept with chance exp(−d / t), with t falling geometrically from 300 to 5. Then the best board seen is climbed until no change of one square to any of the 26 faces, and no swap, raises the score. The settings were fixed from two pilot searches with seed 900, which the main run does not use.

| Searches | Seeds | Best found | Searches ending on it | Above Boyan's 10,112 | Median end |
|---:|---|---|---:|---:|---:|
| 1,920 | 48 seeds, 40 searches each (GitHub Actions run 44725584401) | 10,397 points, 2,338 words | 269 (14.0%, 12.5% to 15.6%) | 638 | 9,944 |

- **Published boards.** Vanderkam's [hybrid-boggle](https://github.com/danvk/hybrid-boggle) repository lists `ligdrmanesietildsracsepes` as the best 5 by 5 board found for ENABLE2K, at 10,406 points from 2,344 words, with "optimality unknown". With `enable1.txt` it scores 10,397 from 2,338 words, the best board found here. Adamovsky's [DeepSearch](https://pages.pathcom.com/~vadco/deep.html) page (TWL06) gives `RSLCSDEIAEGNTRPATESESMIDR`, 10,769 points; with `enable1.txt` it scores 10,383 from 2,285 words, the second-best board found here (49 searches). Both are found many times, from random starts. That is evidence, not proof, that no board nearby scores more.
- **Bounds.** No published bound settles the 5 by 5 case. Vanderkam ([2025](https://arxiv.org/abs/2507.02117)) proved the best 4 by 4 board by branch and bound; he estimates that the same search for 5 by 5 boards would take about a billion CPU years. No exhaustive or branch-and-bound result for 5 by 5 boards was found.
- **Boards counted.** Boards are counted up to rotation and reflection. The 1,920 searches ended on 648 different boards; the ten best are in `results/best-5x5.json`, and every search is in `results/anneal-5x5.jsonl`.

![The best 4 by 4 board for ENABLE2K, P E R S / L A T G / S I N E / T E R S, with "replastering" traced through twelve of its cubes.](figures/best-board.svg)

*The best 4 by 4 board for ENABLE2K (Vanderkam, 2025), with its longest word.*

## Files and usage

- `board.py` has the cubes, the board, the word search and the sampler.
- It also has the test of which words are possible, the roll counts, and hill climbing.
- `figures.py` draws boards for the notebook and writes the three SVGs here.
- `word_probability.py` counts short-word chances and bounds every longer dictionary entry.
- `unseen.py` evaluates missing appearances and missing vocabulary on seeded, held-out boards.
- `anneal.c` and `anneal.py` score boards fast and search 5 by 5 boards; `results/` holds every search and the summary.

The notebook and the tests import both modules.

```bash
uv run --group boggle --with jupyter jupyter lab boggle/boggle.ipynb
uv run --group boggle python -m boggle.figures   # the SVGs in figures/
uv run python -m boggle.anneal check                                   # C and Python scores agree
uv run python -m boggle.anneal run --seed 1 --runs 40 --procs 4 --out runs/   # about an hour on 4 cores
uv run python -m boggle.anneal summary runs/*/anneal-*.jsonl           # writes results/
uv run pytest tests/test_boggle.py    # about a minute
```

## Questions left open

- **Findability and cancellation.** Whether a player finds a word, and whether an opponent finds it too, needs an experiment with people; the post describes one.
- **Unseen words.** The original 15,000-board prediction agrees with the mean on 1,000 fresh boards. How stable is that agreement across independent training histories, especially for words of eight or more letters? The earlier three-seed check covers only 100 and 500 training boards. Chao2 estimates a lower bound that remains far below the known vocabulary.
- **Exact chances of longer words.** Words using three faces, and two-face words containing Qu, can now be counted exactly. Longer words have upper bounds from their three-face windows. Their exact board probabilities have not been computed.
- **Other editions.** Big Boggle (5 by 5) and Super Big Boggle (6 by 6) have other cubes and minimum lengths. The published listings of the 5 by 5 set disagree on one cube.
- **The best 5 by 5 board.** 1,920 searches found nothing above 10,397 points, Vanderkam's board. Whether any 5 by 5 board scores more is open: no bound is published, and branch and bound as for 4 by 4 boards is estimated at a billion CPU years. Longer searches, or a pool of boards climbed together as in Vanderkam's search, might find more.
- **The best board for `enable1.txt`.** Vanderkam's proof is for ENABLE2K. Whether `perslatgsineters` is also best for `enable1.txt` has not been checked.
