# Games

[Read on a phone](https://github.com/arclabs561/games/releases/latest/download/Games-Phone.pdf) · [Read on a desktop](https://github.com/arclabs561/games/releases/latest/download/Games-Desktop.pdf) · [Download individual papers](../README.md#read-without-running-code)

The left side of the contents opens a short chapter. The right side opens its paper. You can start at either end. A paper gives the rules, so you can read it without the chapter.

For the chapter alone, `just chapter maps` writes desktop spreads and a phone
edition to `dist/chapters`. Replace `maps` with another game’s catalog slug.
For one paper, `just paper maps` rebuilds its print, phone and HTML editions.
It also builds any required standalone figure. Use `just papers` for the whole catalog.
For HTML alone, run `just paper-html pokemon`. Run `just paper-site` to build
the catalog at `dist/papers/index.html` with the PDFs that `just papers` last built.
Only `just publish-papers PATH` copies it to a registered private gallery.
For the full mathematical paper on sorting a bookcase, read
[the desktop PDF](https://github.com/arclabs561/games/releases/latest/download/maps.pdf) or [the phone PDF](https://github.com/arclabs561/games/releases/latest/download/maps-phone.pdf).

## Where to start

- **Would you like to see the other four cards?** In [Erase](https://github.com/arclabs561/games/releases/latest/download/erase-phone.pdf), take seven cards and turn over a 2, an 8 and a 0. With addition, multiplication and parentheses, can you make ten using all seven without turning over the rest?
- **Would you spend a turn giving a clue?** In [Hanabi](https://github.com/arclabs561/games/releases/latest/download/hanabi-phone.pdf) a clue lets your partner act before anyone draws the last card. In [Mastermind](https://github.com/arclabs561/games/releases/latest/download/mastermind-phone.pdf) a guess you know is wrong can guarantee a win on the next turn.
- **How good is the best move?** In [Tenzi](https://github.com/arclabs561/games/releases/latest/download/tenzi-phone.pdf) count the ties before choosing the fastest rule. In [Yahtzee](https://github.com/arclabs561/games/releases/latest/download/yahtzee-phone.pdf) ask what the other player scored. A single point can change which dice to keep.
- **Could every part fit and the whole fail?** Put nine [Spot It](https://github.com/arclabs561/games/releases/latest/download/spot_it-phone.pdf) cards on the table and leave the tenth face down. Its existence can force a match. In [Drive Ya Nuts](https://github.com/arclabs561/games/releases/latest/download/drive_ya_nuts-phone.pdf), try turning the pieces over. Every corner can work on its own and the ring still fails.
- **Who chose the measure?** A [trader](https://github.com/arclabs561/games/releases/latest/download/ev_nova-phone.pdf) has to decide how much a landing costs. Someone arranging a [shelf by color](https://github.com/arclabs561/games/releases/latest/download/maps-phone.pdf) has to decide whether one jarring pair of colors matters more than a dozen small jumps.

## Follow a claim

Choose **Check** in the book. For each game there is one claim, the conditions it needs and a way to check it. **Reading** leads to another writer’s account. Links to the papers and chapters work offline. Links to websites and the online repository require a connection.

Take [FreeCell](../freecell/). A legal move from deal 5319 leaves no way to win under the one-cell rules. The [saved record](../freecell/results/home-choice-5319.json) supplies two winning lines and all eight ways play can end after the mistake. You can check the eight rows by hand or [regenerate the 20 positions](../freecell/home_choice.py). A [second move generator](../tests/test_freecell_home_choice.py) checks every step for a way out.

## Build and verify

Use the [repository setup](../README.md#usage). Run these from the repository root.

```sh
just book
just book-check
```

The first command builds the individual papers, the two introductory booklets and both books. The [catalog](catalog.json) fixes the order and pairs each chapter with a paper, a related study and a test. The [binder](build.py) compiles the chapters in memory and places the original paper pages without retyping them. The [index](book-index.json) counts PDF pages from one. Paper page numbers restart in each paper.

The second command checks different kinds of evidence.

- **Example replay.** Each catalog entry names a test. The [Boggle test](../tests/test_boggle_word_probability.py), for instance, checks the difference between paths and boards. A test of a small example makes no general claim about every board.
- **Proofs.** [The constraint checks](../tools/prove_book.py) ask Z3 for legal dice assignments, type covers and rings of nuts. Python checks the witnesses. For Cannonballs, Z3 also looks for a counterexample to the forward and backward steps for widths five and seven. The negative results rely on the encoding, input data and solver. [Erase](../erase/smt/z3_lemmas.py) checks arithmetic lemmas separately.
- **Publication checks.** The [verifier](verify.py) reopens both books, compares the embedded page contents with each original and checks the destinations of links and bookmarks. It deliberately swaps two valid contents links and redirects chapter and paper footers to prove the checker notices.

These checks cover specific claims. Assumed clocks and opponents still need measurements. Repeating the full EV Nova map search requires an original game export, which is absent from the checkout.
