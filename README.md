# Games

**Read the book** · [Phone](https://github.com/arclabs561/games/releases/latest/download/Games-Phone.pdf) · [Desktop](https://github.com/arclabs561/games/releases/latest/download/Games-Desktop.pdf) · [Individual papers](#read-without-running-code)

Each game has a short chapter and a full paper. Try the question first. Follow **Full paper** for the argument or **Check** to see which assumption makes the answer work.

Shuffle T, E, E and A into the center and three corners of an otherwise empty 3 by 3 Boggle board. EAT and TEA average the same number of paths. Why does TEA score twice as often?

[*One word, two ways*](https://github.com/arclabs561/games/releases/latest/download/notebooks-phone.pdf) starts here. In each of the six problems, try changing what you count. In Boggle, a second path to a word earns you nothing. [Print edition](https://github.com/arclabs561/games/releases/latest/download/notebooks.pdf).

## Try a puzzle

[Phone booklet](https://github.com/arclabs561/games/releases/latest/download/puzzles-phone.pdf) · [Print edition](https://github.com/arclabs561/games/releases/latest/download/puzzles.pdf)

In [Erase](QUESTIONS.md#erase), pair two cards to make ten. Discard any you used from your hand. Cards on the table stay put. You hold a 1 and a 9, and there’s another 9 on the table. Which 9 should you use?

- [Boggle](QUESTIONS.md#boggle) · The dice can spell CUP and CAKE. Can they spell CUPCAKE?
- [Spot It](QUESTIONS.md#spot-it) · Someone copied one picture wrong. Can you fix the card without seeing it?
- [Mastermind](QUESTIONS.md#mastermind) · Which of two guesses guarantees a win against six possible passwords?
- [Egyptian Ratscrew](QUESTIONS.md#egyptian-ratscrew) · Deal nine cards to three players. How long until the first slap?

## Studies

For a decision at the table, try the [worked examples](QUESTIONS.md#worked-examples). The [book guide](book/README.md) explains how to follow a result back to its source.

**[Battle Line](battle_line/)** · Your red 7–8–9 faces a blue 8–9. Why can you claim the flag after you play the blue 10 elsewhere, but not while you hold it?

**[Boggle](boggle/)** · When you see TEA, check whether T touches A. If it does, the same cubes spell EAT and ATE. Can a board have all three words without a single such triangle?

**[Cannonballs](cannonballs/)** · Stack 24 square layers and you get 4,900 balls. Lay them flat and they make a 70 by 70 square. Watson proved in 1918 that the only other square pile that does this is a single ball.

**[Chess](chess_ratings/)** · In the Lichess rating model, a player can lose the question mark at breakfast and get it back by dinner without another game. The rating stays put while its uncertainty grows.

**[Codenames](codenames/)** · Suppose both teams can find two words each turn after this one. A gamble that helps with four words left per team hurts with five. [Play out the two races](codenames/README.md#when-a-better-turn-loses-the-race).

**[Drive Ya Nuts](drive_ya_nuts/)** · The original puzzle has one solution up to rotation. Another set has twenty, yet one of its seven pieces never sits in the middle.

**[Egyptian Ratscrew](egyptian_ratscrew/)** · Give the next slap to whoever holds fewer cards. Now try giving it to whoever holds more. In [one nine-card deal](egyptian_ratscrew/nine-cards.md), each player gets half the slaps either way. The gap between slaps changes from 35 cards to 57.

**[Erase](erase/)** · You hold a 1 and a 9, and there’s another 9 in the center. Use your own 9. Taking hand pairs first improves the result of [17.09% of matches](erase/classroom.md#which-matches-does-the-rule-change) for a player who had been picking any legal pair.

**[EV Nova](ev_nova/)** · A round trip between Port Kane and Altia pays 217 credits per ton per jump. Trading between two stations in the same system earns 334 per ton without a jump. How much time does a landing cost?

**[FreeCell](freecell/)** · On deal 27708 with one free cell, you can send the 4♣ home. You can also send the 6♠ home. Why can’t you [do both](freecell/README.md#where-the-black-cards-stop)?

**[Hanabi](hanabi/)** · In [one endgame](hanabi/results/forced-choice.md), a clue before the last draw lets the team score 25 on all 120 hidden orders. After a discard, even perfect memory can leave you guessing among five cards.

**[Maps](maps/)** · On a shelf of 139 colors, the order with the least total color change has a bigger single jump than necessary. The book next to black tells you how much better you can do.

**[Mastermind](mastermind/)** · Over all 1,296 codes, a five-guess guarantee costs one extra guess in total. Give just one secret twice the weight and [the same two strategies swap places](mastermind/README.md#who-pays-the-extra-guess).

**[Peggle](peggle/)** · Two evenly matched friends start by treating every win rate as equally likely. If they check after every duel, there’s a 53% chance that within 100 duels one of them will be at least 95% sure they’re better.

**[Pokémon](pokemon/)** · Can one team of six hold its own against all 3,838,380 teams in the study? Three can when only types count. Give each Pokémon four fixed moves and none can.

**[Spot It](spot_it/)** · With card numbers and picture names fixed, the deck can [correct any three copying errors](spot_it/results/observed.md#how-many-errors-can-the-deck-correct). Four can leave two equally good repairs.

**[Tenzi](tenzi/)** · Allow switching and a faster rule can win more races and lose more. Some [ties](tenzi/README.md#does-the-fastest-rule-win-the-most-races) go each way.

**[Yahtzee](yahtzee/)** · With four ones and a six, [keep the six to beat 252](yahtzee/README.md#what-if-your-opponent-has-finished). To beat 253 with the same scorecard, keep the ones. What changes if a tie counts half?

**[Yu-Gi-Oh!](yugioh/)** · Swap an extender for a thirteenth starter. In the example deck, more opening hands have a starter but fewer have both cards the combo needs.

[Open questions](OPEN.md) collects the unsolved problems and unfinished experiments from the game folders.

## Read without running code

**Notebooks.** GitHub previews the saved text, figures and code. Start with [Boggle](boggle/boggle.ipynb), [Egyptian Ratscrew](egyptian_ratscrew/egyptian_ratscrew.ipynb) or [Pokémon](pokemon/pokemon.ipynb).

In Maps, try sorting [books by color](maps/shelf.ipynb) or making a Codenames guess after a [random projection](maps/jl.ipynb). Compare the same Pokémon on two kinds of maps in [SNE and t-SNE](maps/sne.ipynb) and [Self-organizing maps](maps/som.ipynb).

**Papers in book order.** Each study links to its code and results. Both PDF sizes use the same source.

| Chapter | Study | Phone | Print | Source |
|---|---|---|---|---|
| 1 | [Boggle](boggle/) | [Phone](https://github.com/arclabs561/games/releases/latest/download/boggle-phone.pdf) | [Print](https://github.com/arclabs561/games/releases/latest/download/boggle.pdf) | [Typst](boggle/boggle.typ) |
| 2 | [Drive Ya Nuts](drive_ya_nuts/) | [Phone](https://github.com/arclabs561/games/releases/latest/download/drive_ya_nuts-phone.pdf) | [Print](https://github.com/arclabs561/games/releases/latest/download/drive_ya_nuts.pdf) | [Typst](drive_ya_nuts/drive_ya_nuts.typ) |
| 3 | [Spot It](spot_it/) | [Phone](https://github.com/arclabs561/games/releases/latest/download/spot_it-phone.pdf) | [Print](https://github.com/arclabs561/games/releases/latest/download/spot_it.pdf) | [Typst](spot_it/spot_it.typ) |
| 4 | [FreeCell](freecell/) | [Phone](https://github.com/arclabs561/games/releases/latest/download/freecell-phone.pdf) | [Print](https://github.com/arclabs561/games/releases/latest/download/freecell.pdf) | [Typst](freecell/freecell.typ) |
| 5 | [Mastermind](mastermind/) | [Phone](https://github.com/arclabs561/games/releases/latest/download/mastermind-phone.pdf) | [Print](https://github.com/arclabs561/games/releases/latest/download/mastermind.pdf) | [Typst](mastermind/mastermind.typ) |
| 6 | [Cannonballs](cannonballs/) | [Phone](https://github.com/arclabs561/games/releases/latest/download/cannonballs-phone.pdf) | [Print](https://github.com/arclabs561/games/releases/latest/download/cannonballs.pdf) | [Typst](cannonballs/cannonballs.typ) |
| 7 | [Hanabi](hanabi/) | [Phone](https://github.com/arclabs561/games/releases/latest/download/hanabi-phone.pdf) | [Print](https://github.com/arclabs561/games/releases/latest/download/hanabi.pdf) | [Typst](hanabi/hanabi.typ) |
| 8 | [Codenames](codenames/) | [Phone](https://github.com/arclabs561/games/releases/latest/download/codenames-phone.pdf) | [Print](https://github.com/arclabs561/games/releases/latest/download/codenames.pdf) | [Typst](codenames/codenames.typ) |
| 9 | [Yu-Gi-Oh!](yugioh/) | [Phone](https://github.com/arclabs561/games/releases/latest/download/yugioh-phone.pdf) | [Print](https://github.com/arclabs561/games/releases/latest/download/yugioh.pdf) | [Typst](yugioh/yugioh.typ) |
| 10 | [Egyptian Ratscrew](egyptian_ratscrew/) | [Phone](https://github.com/arclabs561/games/releases/latest/download/egyptian_ratscrew-phone.pdf) | [Print](https://github.com/arclabs561/games/releases/latest/download/egyptian_ratscrew.pdf) | [Typst](egyptian_ratscrew/egyptian_ratscrew.typ) |
| 11 | [Chess ratings](chess_ratings/) | [Phone](https://github.com/arclabs561/games/releases/latest/download/chess_ratings-phone.pdf) | [Print](https://github.com/arclabs561/games/releases/latest/download/chess_ratings.pdf) | [Typst](chess_ratings/chess_ratings.typ) |
| 12 | [Peggle](peggle/) | [Phone](https://github.com/arclabs561/games/releases/latest/download/peggle-phone.pdf) | [Print](https://github.com/arclabs561/games/releases/latest/download/peggle.pdf) | [Typst](peggle/peggle.typ) |
| 13 | [Erase](erase/) | [Phone](https://github.com/arclabs561/games/releases/latest/download/erase-phone.pdf) | [Print](https://github.com/arclabs561/games/releases/latest/download/erase.pdf) | [Typst](erase/paper/erase.typ) |
| 14 | [Tenzi](tenzi/) | [Phone](https://github.com/arclabs561/games/releases/latest/download/tenzi-phone.pdf) | [Print](https://github.com/arclabs561/games/releases/latest/download/tenzi.pdf) | [Typst](tenzi/tenzi.typ) |
| 15 | [Yahtzee](yahtzee/) | [Phone](https://github.com/arclabs561/games/releases/latest/download/yahtzee-phone.pdf) | [Print](https://github.com/arclabs561/games/releases/latest/download/yahtzee.pdf) | [Typst](yahtzee/yahtzee.typ) |
| 16 | [Escape Velocity Nova](ev_nova/) | [Phone](https://github.com/arclabs561/games/releases/latest/download/ev_nova-phone.pdf) | [Print](https://github.com/arclabs561/games/releases/latest/download/ev_nova.pdf) | [Typst](ev_nova/ev_nova.typ) |
| 17 | [Pokémon](pokemon/) | [Phone](https://github.com/arclabs561/games/releases/latest/download/pokemon-phone.pdf) | [Print](https://github.com/arclabs561/games/releases/latest/download/pokemon.pdf) | [Typst](pokemon/pokemon.typ) |
| 18 | [Maps](maps/) | [Phone](https://github.com/arclabs561/games/releases/latest/download/maps-phone.pdf) | [Print](https://github.com/arclabs561/games/releases/latest/download/maps.pdf) | [Typst](maps/maps.typ) |

The [shared Erase page](https://docs.google.com/document/d/1VdsI4VDYDi-eOqQqQE0bXnzDgYPOyanYno4YNuDiPMU) keeps earlier editions and their changelog.

**Diagrams and proofs.** Look at the seven hexagons at the top of the [Drive Ya Nuts solver](drive_ya_nuts/solver.py). Fix the middle nut. At each outer position only one number can face the center, so a piece fits there in at most one orientation. [The twenty-solution puzzle](drive_ya_nuts/README.md#twenty-solutions-yet-one-nut-cannot-be-the-center) asks the reverse question. Can a piece be shut out of the center in every solution?

## Usage

The repository is a [uv](https://docs.astral.sh/uv/) project and needs Python 3.12 or later.

```bash
uv sync --locked --all-groups --no-group codenames-gpu --no-group hanabi-jax   # every game's packages, plus pytest, ruff and ty (the two groups left out are CUDA builds, for GPU jobs)
uv run pytest
uv run ruff check
TY_UV=scripts uv run ty check    # also checks each Erase script in its own environment
just ci                          # lint, formatting, types, tests and notebook replay
```

### Build the offline readers

For offline reading, `just reader` builds two files. In `dist/questions.html`, open the hint, the answer or a passage from the study. In `dist/notebooks.html`, follow the calculations with saved figures, formulas and code you can expand.

For HTML papers, `just paper-html pokemon` builds one paper. `just paper-site`
builds the full library at `dist/papers/index.html`, with the phone and print
PDFs that `just papers` last built. The [book guide](book/README.md) describes the
shared catalog and edition commands.

To compare revisions at phone and desktop sizes, [review the rendered pages](docs/review.md). The reviewer saves the strongest version it has seen for each reader task.

### Replay the original records

Run `just evidence-check` to see the six archive checks and their inputs.
With the relevant dependency groups installed, `just evidence-check p11 p14`
requires both Pokémon checks to run without skips. Use `all` for all six.

The FreeCell and Hanabi checks need records outside a checkout of main. The ordinary test suite skips them when their inputs are unset. Run `just evidence` to require both. It checks the FreeCell survey against the archived solver records and repeats the Hanabi deductions from the original games.

Fetch the [three FreeCell compute commits](freecell/README.md#data) or point `FREECELL_SURVEY_REPO` at a clone that has them. Follow the [Hanabi download instructions](hanabi/results/matched.md#reproduce) or set `AH2AC2` to the folder holding the four files. The defaults are this checkout and `data/ah2ac2`.

The [Pokémon replay guide](pokemon/README.md#replay-an-emerald-battle-from-a-checkout)
uses `just frontier-setup DEPS` to fetch and build pinned external dependencies,
then `just frontier-check DEPS` to replay recorded battles and run the tests.
It also explains which checks need separate historical archives.

### Run a study

The [experiment index](experiments/README.md) links plans and results across
games. For Pokémon, the [Frontier study index](pokemon/results/frontier-studies.md)
tracks the later team, player and tournament experiments.

Each game except Erase is a Python package. Run a module from the repository root:

```bash
uv run python -m drive_ya_nuts.solver
uv run python -m hanabi.information
uv run python -m peggle.peggle
uv run python -m pokemon.graph   # writes display/graph.json, then serves the page on port 8000
uv run python -m tenzi.tenzi
```

A game's third-party packages are the dependency group named after its folder (`uv run --group tenzi ...`). The Erase scripts stay standalone, as the paper describes: most need only the standard library, and the z3 checks list their packages in an inline header (PEP 723) that `uv run` reads:

```bash
python3 erase/erase.py 4 4 6 9 5 8 5 --center 7 5 1 8
uv run erase/smt/z3_lemmas.py
```

The five puzzles and their answers come from [QUESTIONS.md](QUESTIONS.md). Run `just papers` to rebuild both booklets and all the papers. Run `just book` to include both bound editions and the independent link checks.

The PDFs are not in Git. The links above download the newest [release](https://github.com/arclabs561/games/releases/latest), and pushing a tag named `papers-` and the date publishes a new one. CI builds and checks every PDF on each push and keeps them with the run for 14 days.

Each paper has a Typst source in its game's folder. `uv run tools/typst_vendor.py peggle/peggle.typ` builds one, even when the Typst package registry is unreachable. It uses only Typst's own fonts and any committed beside the paper, and the PDFs record no build date, so a rebuild gives the same bytes.

To build just the notebook collection without Jupyter, run `uv run --group tools python tools/read_notebooks.py`. To execute a notebook, use its folder's dependency group:

```bash
uv run --group boggle --with jupyter jupyter lab boggle/boggle.ipynb
```

Run `just notebooks` to replay the saved text and figures. CI uses [nbval](https://github.com/computationalmodelling/nbval) with a [pixel comparison](tests/nbval_figures.py) for plots. To refresh one notebook, run `uv run jupyter execute --inplace` on its file. Use `just execute` for all seven.

The [six study skills](AGENTS.md#skills) cover proofs, experiments, notebooks and writing. Run `just plugin` to package them from the current commit.

Before revising a study, [check whether its question fits the game](docs/review.md#would-a-player-ask-this). Run `just review-relevance --out .state/questions` to preview the evidence locally.

## License

The code is under the MIT license. The data files come from the sources named in each folder's README, and keep those sources' terms.
