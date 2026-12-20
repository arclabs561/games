# Games

[Read on a phone](Games-Phone.pdf) · [Read on a desktop](Games-Desktop.pdf) · [Download individual papers](../README.md#read-without-running-code)

The left side of the contents opens a short chapter. The right side opens its paper. You can start at either end. A paper gives the rules, so you can read it without the chapter.

## Where to start

- **Would you like to see the other four cards?** In [Erase](../erase/paper/erase-phone.pdf), take seven cards and turn over a 2, an 8 and a 0. With addition, multiplication and parentheses, can you make ten using all seven without turning over the rest?
- **Would you spend a turn giving a clue?** In [Hanabi](../hanabi/hanabi-phone.pdf) a clue lets your partner act before anyone draws the last card. In [Mastermind](../mastermind/mastermind-phone.pdf) a guess you know is wrong can guarantee a win on the next turn.
- **How good is the best move?** In [Tenzi](../tenzi/tenzi-phone.pdf) count the ties before choosing the fastest rule. In [Yahtzee](../yahtzee/yahtzee-phone.pdf) ask what the other player scored. A single point can change which dice to keep.
- **Could every part fit and the whole fail?** Put nine [Spot It](../spot_it/spot_it-phone.pdf) cards on the table and leave the tenth face down. Its existence can force a match. In [Drive Ya Nuts](../drive_ya_nuts/drive_ya_nuts-phone.pdf), try turning the pieces over. Every corner can work on its own and the ring still fails.
- **Who chose the measure?** A [trader](../ev_nova/ev_nova-phone.pdf) has to decide how much a landing costs. Someone arranging a [shelf by color](../maps/maps-phone.pdf) has to decide whether one jarring pair of colors matters more than a dozen small jumps.

## Follow a claim

Choose **Check** in the book. For each game there is one claim, the conditions it needs and a way to check it. **Reading** leads to another writer’s account. Links to the papers and chapters work offline. Links to websites and the online repository require a connection.

Take [FreeCell](../freecell/). A legal move from deal 5319 leaves no way to win under the one-cell rules. The [saved record](../freecell/results/home-choice-5319.json) supplies counts and winning lines. To check the loss, [regenerate the 20 positions](../freecell/home_choice.py). A [second move generator](../tests/test_freecell_home_choice.py) checks that the starting position belongs to the set, no member wins and every legal move stays inside. That last condition rules out a path of any length.

## Build and verify

Use the [repository setup](../README.md#usage). Run these from the repository root.

```sh
just book
just book-check
```

The first command builds the individual papers, the two introductory booklets and both books. The [catalog](catalog.json) fixes the order and pairs each chapter with a paper, a related study and a test. The [binder](build.py) compiles the chapters in memory and places the original paper pages without retyping them. The [index](book-index.json) counts PDF pages from one. Paper page numbers restart in each paper.

The second command checks different kinds of evidence.

- **Example replay.** Each catalog entry names a test. The [Boggle test](../tests/test_boggle_word_probability.py), for instance, checks the difference between paths and boards. A test of a small example makes no general claim about every board.
- **Finite proofs.** [The constraint checks](../tools/prove_book.py) ask Z3 for legal dice assignments, type covers and rings of nuts. A smaller impossible cover and a working cover together give the minimum. Python checks the witnesses. The negative results rely on the encoding, input data and solver. [Erase](../erase/smt/z3_lemmas.py) checks arithmetic lemmas separately.
- **Publication checks.** The [verifier](verify.py) reopens both books, compares the embedded page contents with each original and checks the destinations of links and bookmarks. It deliberately swaps two valid contents links and redirects chapter and paper footers to prove the checker notices.

These checks cover specific claims. Assumed clocks and opponents still need measurements. Repeating the full EV Nova map search requires an original game export, which is absent from the checkout.
