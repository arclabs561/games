# Games

Questions about games and puzzles, answered with code.

## Try a puzzle

You have a 1 and a 9. Another 9 sits in the middle, where anyone can use it as often as they like. Which 9 should you spend? [Play the deal in Erase](QUESTIONS.md#erase).

Four more puzzles come with a hint and a way to check your answer.

- [Boggle](QUESTIONS.md#boggle) · The dice can spell CUP and CAKE. Can they spell CUPCAKE?
- [FreeCell](QUESTIONS.md#freecell) · The 3♦ can go home. What would you lose by sending it?
- [Mastermind](QUESTIONS.md#mastermind) · Which of two guesses guarantees a win against six possible passwords?
- [Egyptian Ratscrew](QUESTIONS.md#egyptian-ratscrew) · Deal nine cards to three players. Who wins?

## Studies

Each folder starts with a result and shows how to check it. The [worked examples](QUESTIONS.md#worked-examples) explore what changes when you vary a rule or an assumption.

| Game | One result | Folder |
|---|---|---|
| **Boggle** | With the New Boggle dice rolled and placed uniformly, “toe” appears on 19.0966% of boards. No other word in the ENABLE list is as likely. | [`boggle/`](boggle) |
| **Cannonballs** | Stack 24 square layers and you get 4,900 balls. Lay them flat and they make a 70 by 70 square. Watson proved in 1918 that the only other square pile that does this is a single ball. | [`cannonballs/`](cannonballs) |
| **Chess** | When does a new blitz rating lose its question mark? Of 963 Lichess newcomers followed for at least 30 games, 960 crossed the estimated cutoff. Among those 960 the median was 11 games. | [`chess_ratings/`](chess_ratings) |
| **Codenames** | Can you guess what someone else picked? Given the clue and the words left on the board, gpt-oss-120b matched the player on 358 of 551 single-pick turns in 68 held-out games. | [`codenames/`](codenames) |
| **Drive Ya Nuts** | The seven original nuts fit together in exactly one way. Among all solvable sets of seven distinct nuts, about 79% also have a unique solution. The search counts every arrangement. | [`drive_ya_nuts/`](drive_ya_nuts) |
| **Egyptian Ratscrew** | Shuffle two jacks, two twos and one each of 3 through 7. Deal three cards each to three players. With fair slaps on every pair and sandwich, about 2.52% of games last forever. | [`egyptian_ratscrew/`](egyptian_ratscrew) |
| **Erase** | Can every deal make ten? Even allowing addition, subtraction and multiplication, an exact count leaves 12,362,536 stuck deals out of 2,530,881,913,560, about one in 204,722. | [`erase/`](erase) |
| **EV Nova** | Buy Equipment at Port Kane and sell it at Altia. Bring Medical Supplies back. The round trip pays 217 credits per ton per jump. Two routes tie it at the start of EV Nova 1.1.1, counting jumps with one landing per system visit. | [`ev_nova/`](ev_nova) |
| **FreeCell** | Microsoft deal 11982 is the only one of the first 32,000 that cannot be won with four free cells. With three free cells, exhaustive search finds 199 losses. | [`freecell/`](freecell) |
| **Hanabi** | With one turn left, only the blue five can make 25. In [one legal game](hanabi/results/forced-choice.md), every ordering of your five hidden cards fits everything you have seen. A perfect memory still leaves five possible plays. | [`hanabi/`](hanabi) |
| **Maps** | Sorting books by hue puts the grays at the red end. For 139 CSS colors, the jumps between neighbors add up to 3.1 times the smallest possible total in Oklab. | [`maps/`](maps) |
| **Mastermind** | Play each of the 1,296 possible codes once. The best strategy takes 5,625 guesses in total. Guaranteeing a win within five guesses raises that total to 5,626. | [`mastermind/`](mastermind) |
| **Peggle** | Win six games out of ten. If each game has the same independent win probability and all win rates started equally plausible, the chance that yours exceeds one half is 743/1024, about 73%. | [`peggle/`](peggle) |
| **Pokémon** | How many attacking types cover all 18 defending types for super-effective damage? Counting every set gives ten ways with seven types and none with six. | [`pokemon/`](pokemon) |
| **Spot It** | Mistaking a snowman for a lightbulb broke twelve matches in a scan of 55 cards. With the card numbers and picture names fixed, you can [correct any three misread symbols](spot_it/results/observed.md#how-many-errors-can-the-deck-correct). Four can leave a tie. | [`spot_it/`](spot_it) |
| **Tenzi** | Keeping the largest group gives the best chance of finishing by any roll with ten six-sided dice. [With ten-sided dice and permission to keep two pairs](tenzi/README.md#when-two-faces-help), one extra roll can reverse the choice. | [`tenzi/`](tenzi) |
| **Yahtzee** | Give each player their own dice and scorecard. A player aiming for the highest average score beats the eight-rule cheat sheet in 57.03% of games. Counting both score distributions includes ties. | [`yahtzee/`](yahtzee) |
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
