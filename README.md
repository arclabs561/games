# Games

Questions about games and puzzles, answered with code.

## Try a puzzle

In [Erase](QUESTIONS.md#erase), pair two cards to make ten. Discard any you used from your hand. Cards on the table stay put. You hold a 1 and a 9, and there’s another 9 on the table. Which 9 should you use?

- [Boggle](QUESTIONS.md#boggle) · The dice can spell CUP and CAKE. Can they spell CUPCAKE?
- [Spot It](QUESTIONS.md#spot-it) · Someone copied one picture wrong. Can you fix the card without seeing it?
- [Mastermind](QUESTIONS.md#mastermind) · Which of two guesses guarantees a win against six possible passwords?
- [Egyptian Ratscrew](QUESTIONS.md#egyptian-ratscrew) · Deal nine cards to three players. Who wins?

## Studies

Try the [worked examples](QUESTIONS.md#worked-examples) or go straight to a game.

| Game | One result | Folder |
|---|---|---|
| **Boggle** | See TEA? In a simulation with the New Boggle dice, about two thirds of the boards with TEA also had both EAT and ATE. | [`boggle/`](boggle) |
| **Cannonballs** | Stack 24 square layers and you get 4,900 balls. Lay them flat and they make a 70 by 70 square. Watson proved in 1918 that the only other square pile that does this is a single ball. | [`cannonballs/`](cannonballs) |
| **Chess** | A Lichess rating can lose its question mark at breakfast and get it back by dinner without another game. The rating stays put while its uncertainty grows. | [`chess_ratings/`](chess_ratings) |
| **Codenames** | Which clues work with a new partner? On 375 boards, training with several partners helped with the word-vector guessers and hurt with GPT and Llama. | [`codenames/`](codenames) |
| **Drive Ya Nuts** | The original puzzle has one solution up to rotation. Another set has twenty, yet one of its seven pieces never sits in the middle. | [`drive_ya_nuts/`](drive_ya_nuts) |
| **Egyptian Ratscrew** | Shuffle two jacks, two twos and one each of 3 through 7. Deal three cards each to three players. With fair slaps on every pair and sandwich, about 2.52% of games last forever. | [`egyptian_ratscrew/`](egyptian_ratscrew) |
| **Erase** | Taking pairs from your own hand first always works as well as possible in the pairs game. Allow larger groups and the only available pair can cost you the game. | [`erase/`](erase) |
| **EV Nova** | Buy Equipment at Port Kane and sell it at Altia. Bring Medical Supplies back. The round trip pays 217 credits per ton per jump. Two routes tie it at the start of EV Nova 1.1.1, counting jumps with one landing per system visit. | [`ev_nova/`](ev_nova) |
| **FreeCell** | Microsoft deal 11982 is the only one of the first 32,000 that cannot be won with four free cells. With three free cells, exhaustive search finds 199 losses. | [`freecell/`](freecell) |
| **Hanabi** | In [one endgame](hanabi/results/forced-choice.md), a clue before the last draw lets the team win all 120 deals. After a discard, even perfect memory can leave you guessing among five cards. | [`hanabi/`](hanabi) |
| **Maps** | On a shelf of 139 colors, the order with the least total color change has a bigger single jump than necessary. The book next to black tells you how much better you can do. | [`maps/`](maps) |
| **Mastermind** | Play each of the 1,296 possible codes once. The best strategy takes 5,625 guesses in total. Guaranteeing a win within five guesses raises that total to 5,626. | [`mastermind/`](mastermind) |
| **Peggle** | Two evenly matched friends check after every duel. Under a uniform prior, the chance that one of them becomes 95% sure they’re better within 100 duels is about 53%. | [`peggle/`](peggle) |
| **Pokémon** | Seven attack types can hit every single type for super-effective damage. The first set in the study covers both Water and Ground but misses Water/Ground. | [`pokemon/`](pokemon) |
| **Spot It** | With card numbers and picture names fixed, the deck can [correct any three copying errors](spot_it/results/observed.md#how-many-errors-can-the-deck-correct). Four can leave two equally good repairs. | [`spot_it/`](spot_it) |
| **Tenzi** | Keeping the largest group gives the best chance of finishing by any roll with ten six-sided dice. [With ten-sided dice and permission to keep two pairs](tenzi/README.md#when-two-faces-help), one extra roll can reverse the choice. | [`tenzi/`](tenzi) |
| **Yahtzee** | Only Chance is open. You roll four ones and a six. In one endgame, you should keep the six against one opponent and the ones against three. | [`yahtzee/`](yahtzee) |
| **Yu-Gi-Oh!** | Going second in a 40-card deck with 12 starters and 12 separate hand traps, you have a trap for the opponent’s first turn and a starter by your own first draw 75.69% of the time. | [`yugioh/`](yugioh) |

Each folder's README gives the rest of its results, its files and how to run them. [`OPEN.md`](OPEN.md) collects the open questions of every folder's README in one list, with a rough status for each. Run `python3 tools/open_questions.py` to rebuild it.

## Read without running code

**Notebooks.** GitHub previews the saved text, figures and code. Start with [Boggle](boggle/boggle.ipynb), [Egyptian Ratscrew](egyptian_ratscrew/egyptian_ratscrew.ipynb) or [Pokémon](pokemon/pokemon.ipynb).

In Maps, try sorting [books by color](maps/shelf.ipynb) or making a Codenames guess after a [random projection](maps/jl.ipynb). Compare the same Pokémon on two kinds of maps in [SNE and t-SNE](maps/sne.ipynb) and [Self-organizing maps](maps/som.ipynb).

For offline reading, `just reader` builds two files. In `dist/questions.html`, open the hint, the answer or a passage from the study. In `dist/notebooks.html`, follow the calculations with saved figures, formulas and code you can expand.

**Papers.** The phone editions use narrower pages. Both sizes come from the same Typst sources.

| Study | Phone | Print |
|---|---|---|
| [Cannonballs](cannonballs/) | [Phone PDF](cannonballs/cannonballs-phone.pdf) | [Print PDF](cannonballs/cannonballs.pdf) |
| [Drive Ya Nuts](drive_ya_nuts/) | [Phone PDF](drive_ya_nuts/drive_ya_nuts-phone.pdf) | [Print PDF](drive_ya_nuts/drive_ya_nuts.pdf) |
| [Egyptian Ratscrew](egyptian_ratscrew/) | [Phone PDF](egyptian_ratscrew/egyptian_ratscrew-phone.pdf) | [Print PDF](egyptian_ratscrew/egyptian_ratscrew.pdf) |
| [Erase](erase/) | [Phone PDF](erase/paper/erase-phone.pdf) | [Print PDF](erase/paper/erase.pdf) |
| [Peggle](peggle/) | [Phone PDF](peggle/peggle-phone.pdf) | [Print PDF](peggle/peggle.pdf) |
| [Tenzi](tenzi/) | [Phone PDF](tenzi/tenzi-phone.pdf) | [Print PDF](tenzi/tenzi.pdf) |

The [shared Erase page](https://docs.google.com/document/d/1VdsI4VDYDi-eOqQqQE0bXnzDgYPOyanYno4YNuDiPMU) keeps earlier editions and their changelog.

**Diagrams and proofs.** Look at the seven hexagons at the top of the [Drive Ya Nuts solver](drive_ya_nuts/solver.py). Fix the middle nut. At each outer position only one number can face the center, so a piece fits there in at most one orientation. [The twenty-solution puzzle](drive_ya_nuts/README.md#twenty-solutions-yet-one-nut-cannot-be-the-center) asks the reverse question. Can a piece be shut out of the center in every solution?

## Usage

The repository is a [uv](https://docs.astral.sh/uv/) project and needs Python 3.12 or later.

```bash
uv sync --all-groups --no-group codenames-gpu --no-group hanabi-jax   # every game's packages, plus pytest, ruff and ty (the two groups left out are CUDA builds, for GPU jobs)
uv run pytest
uv run ruff check
TY_UV=scripts uv run ty check    # also checks each Erase script in its own environment
just ci                          # the checks CI runs, if `just` is installed
```

### Replay the original records

Two checks need data outside a checkout of main. The ordinary test suite skips them when their inputs are unset. Run `just evidence` to require both. It checks the FreeCell survey against the archived solver records and repeats the Hanabi deductions from the original games.

Fetch the [three FreeCell compute commits](freecell/README.md#data) or point `FREECELL_SURVEY_REPO` at a clone that has them. Follow the [Hanabi download instructions](hanabi/results/matched.md#reproduce) or set `AH2AC2` to the folder holding the four files. The defaults are this checkout and `data/ah2ac2`.

### Run a study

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

Each paper above has a Typst source beside its PDFs. `uv run tools/typst_vendor.py peggle/peggle.typ` builds one, even when the Typst package registry is unreachable. It uses only Typst's own fonts and any committed beside the paper, and the PDFs record no build date, so a rebuild gives the same bytes. CI rebuilds every PDF and fails if one differs from the committed file (`just papers`).

To build just the notebook collection without Jupyter, run `uv run --group tools python tools/read_notebooks.py`. To execute a notebook, use its folder's dependency group:

```bash
uv run --group boggle --with jupyter jupyter lab boggle/boggle.ipynb
```

The committed outputs are checked: CI reruns every notebook with [nbval](https://github.com/computationalmodelling/nbval) and fails if any text output differs, after replacing memory addresses (`tests/nbval_sanitize.cfg`). The plugin `tests/nbval_figures.py` also compares each figure with the committed PNG in the same run. Two figures match if their bytes are equal, or if the root mean square difference of their pixels is at most 0.05 on the 0-255 scale. The bytes seldom match on the CI runners, even when every pixel does, so the pixel comparison is the one that counts. Drawing the same points in another order gives a difference of about 0.004, and removing one small marker from a scatter plot gives about 0.3. On a mismatch it writes both PNGs and their difference to a temporary folder and names it. A cell tagged `nbval-ignore-output`, such as the one that prints the Python version, is run but not compared. To save new outputs after a change, run `uv run jupyter execute --inplace` on the notebook, or `just execute` for all of them.

```bash
uv run pytest -p tests.nbval_figures --nbval --nbval-current-env --nbval-sanitize-with tests/nbval_sanitize.cfg boggle/boggle.ipynb
```

## License

The code is under the MIT license. The data files come from the sources named in each folder's README, and keep those sources' terms.
