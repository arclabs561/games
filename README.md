# Games

When is it smart to make a guess you know is wrong? How often would a coin-flip opponent look better than you? Why can't you send both cards home?

Each folder here takes a game, asks a question like these and works out the answer. You don't need any math or code to start.

**Start here:** [try five short puzzles](QUESTIONS.md), or pick a game you know from the [list](#studies). To read it as a book, get the [phone](https://github.com/arclabs561/games/releases/latest/download/Games-Phone.pdf) or [desktop](https://github.com/arclabs561/games/releases/latest/download/Games-Desktop.pdf) PDF.

## Try a puzzle

In [Erase](QUESTIONS.md#erase), pair two cards to make ten. Discard any you used from your hand. Cards on the table stay put. You hold a 1 and a 9, and there’s another 9 on the table. Which 9 should you use?

- [Boggle](QUESTIONS.md#boggle) · The dice can spell CUP and CAKE. Can they spell CUPCAKE?
- [Spot It](QUESTIONS.md#spot-it) · Someone copied one picture wrong. Can you fix the card without seeing it?
- [Mastermind](QUESTIONS.md#mastermind) · Which of two guesses guarantees a win against six possible passwords?
- [Egyptian Ratscrew](QUESTIONS.md#egyptian-ratscrew) · Deal nine cards to three players. How long until the first slap?

Each has a hint and an answer. To take them with you, get the puzzle booklet for [phone](https://github.com/arclabs561/games/releases/latest/download/puzzles-phone.pdf) or [print](https://github.com/arclabs561/games/releases/latest/download/puzzles.pdf).

## Studies

Each link opens a page with the rules, the answer and how we know it.

### Cards

**[Battle Line](battle_line/)** · Your red 7–8–9 faces a blue 8–9. When can you claim the flag before the last card is played?

**[Codenames](codenames/)** · A risky clue helps when each team has four words left. Why does [the same gamble hurt with five](codenames/README.md#when-a-better-turn-loses-the-race)?

**[Egyptian Ratscrew](egyptian_ratscrew/)** · Should the next slap go to the player with fewer cards or more? [One nine-card deal](egyptian_ratscrew/nine-cards.md) shows what changes.

**[Erase](erase/)** · You hold a 1 and a 9, and there’s another 9 in the center. Which 9 should you use to make ten?

**[FreeCell](freecell/)** · On deal 27708 with one free cell, you can send the 4♣ home, or the 6♠. Why can’t you [do both](freecell/README.md#where-the-black-cards-stop)?

**[Hanabi](hanabi/)** · One card is left to draw. When should you [give a clue first](hanabi/results/forced-choice.md)?

**[Spot It](spot_it/)** · If a few pictures were copied wrong, could you still fix the deck? [Yes, for any three mistakes](spot_it/results/observed.md#how-many-errors-can-the-deck-correct).

**[Yu-Gi-Oh!](yugioh/)** · Is one more starter card always better? It can cost you the second card your combo needs.

### Dice, pegs and puzzles

**[Boggle](boggle/)** · You spot TEA. When do the same dice also spell EAT and ATE?

**[Cannonballs](cannonballs/)** · Stack 24 square layers and you get 4,900 balls. Lay them flat and they make a 70 by 70 square. Does any other pile do that?

**[Drive Ya Nuts](drive_ya_nuts/)** · Seven nuts fit in a ring one way only. Another set fits twenty ways, yet one nut never sits in the middle.

**[Mastermind](mastermind/)** · Can you always crack the code in five guesses? Yes, and sometimes the best guess is one that can’t be right.

**[Tenzi](tenzi/)** · Does the fastest way to roll ten matching dice also [win the most races](tenzi/README.md#does-the-fastest-rule-win-the-most-races)?

**[Yahtzee](yahtzee/)** · You have four ones and a six. Which do you keep? [It depends on the score you need to beat](yahtzee/README.md#what-if-your-opponent-has-finished).

### Video games and ratings

**[Chess](chess_ratings/)** · Why can the question mark beside a Lichess rating come back when you haven’t played?

**[EV Nova](ev_nova/)** · Which trade route pays best once you count the time spent landing?

**[Peggle](peggle/)** · You and an equally good friend compare scores after every duel. How soon will one of you look better?

**[Pokémon](pokemon/)** · Can one team of six hold its own against all 3,838,380 teams in the study?

### Sorting

**[Maps](maps/)** · How would you arrange 139 book spines by color?

More to try: [worked examples from other games](QUESTIONS.md#worked-examples), and the [open questions](OPEN.md) nobody here has answered yet.

## Read without running code

**Notebooks** show the reasoning, pictures and code together, right on GitHub. Start with [Boggle](boggle/boggle.ipynb), [Egyptian Ratscrew](egyptian_ratscrew/egyptian_ratscrew.ipynb) or [Pokémon](pokemon/pokemon.ipynb). Six of the problems are collected in *One word, two ways* ([phone](https://github.com/arclabs561/games/releases/latest/download/notebooks-phone.pdf), [print](https://github.com/arclabs561/games/releases/latest/download/notebooks.pdf)).

In Maps, try sorting [books by color](maps/shelf.ipynb) or making a Codenames guess after a [random projection](maps/jl.ipynb). Compare the same Pokémon on two kinds of maps in [SNE and t-SNE](maps/sne.ipynb) and [Self-organizing maps](maps/som.ipynb).

**Papers** give the full argument for each game.

<details>
<summary>All 18 papers, in book order</summary>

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

</details>

The [book guide](book/README.md) explains how to follow a result back to its source. The [shared Erase page](https://docs.google.com/document/d/1VdsI4VDYDi-eOqQqQE0bXnzDgYPOyanYno4YNuDiPMU) keeps earlier editions and their changelog.

## Usage

Install [uv](https://docs.astral.sh/uv/), then play or run something from this folder:

```bash
uv run python -m mastermind.play     # crack a hidden code
uv run python -m drive_ya_nuts.solver
uv run python -m peggle.peggle
```

To install everything and run the tests:

```bash
uv sync --locked --all-groups --no-group codenames-gpu --no-group hanabi-jax
uv run pytest
```

See [how to build the papers, replay the evidence and run each study](docs/development.md).

## License

The code is under the MIT license. The data files come from the sources named in each folder's README, and keep those sources' terms.
