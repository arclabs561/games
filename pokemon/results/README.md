# Notes on Pokémon

Detail behind the [Pokémon README](../README.md), grouped by question. A Tower
result belongs to the teams, player and opponents it used.
[What is a tournament?](tournaments.md) defines those parts for any game and
says when a ranking carries over to another player.

A code such as P94 is a study number: the 94th planned Pokémon experiment. Its
plan is `experiments/plans/P94.md`, and its write-up, if there is one, is `p94.md`
here. The numbers give the order of planning, not importance.

## Start here

- [What is a tournament, in any Pokémon game?](tournaments.md)
- [Pokémon Battle Frontier cheat sheet](frontier-cheat-sheet.md)
- [What does “best team” mean?](frontier-foundations.md)
- [Frontier study records](frontier-studies.md)
- [How much can five searches establish?](uncertainty.md)
- [Data and licenses](data.md)
- [Commit ids](revisions.csv): some results name a commit by the id it had before
  one image was taken out of the history. This table gives its published id.
  Each pair differs only by that image.

## Which team should I bring to the Tower?

Each ranking belongs to the player and setups its note names. None has been shown
to hold for expert play.

- P80 · [Can a single pass over every trio find a stronger Tower team?](p80.md)
- P81 · [Which Pokémon should I send out first?](p81.md)
- P83 · [Which Pokémon should go first?](p83.md)
- P87 · [Should your fastest Pokémon go first?](p87.md)
- P86 · [How many strong teams can I build without repeating a Pokémon?](p86.md)
- P90 · [Which 24 teams should we test next?](p90.md)
- P93 · [When searching for a team, whom should you copy?](p93.md)
- P75 · [How much does one change matter on a leading trio?](p75.md)
- P66 · [Can we distinguish teams from the middle of the pack?](p66.md)
- P67 · [Tower team tiers remain separated on fresh schedules](p67.md)
- P69 · [Same three species, different builds](p69.md)
- P74 · [Is it worth replacing a Pokémon?](p74.md)
- P71 · [Does combining two good builds help?](p71.md)
- P62 · [None of four fixed level-50 teams reached Silver](p62.md)
- P53 · [Does a team that wins in practice travel well?](p53.md)
- [Do better IVs or better guesses win more Tower battles?](tower-review.md)
- [Review 03 · What would change a player's decision?](review-03.md)
- P14 · [What happened to Salamence?](p14.md)
- P18 · [What does a better player mean in Emerald?](p18-emerald.md)
- [What should a Tower player train?](frontier.md)

## Who should play, and does it change the ranking?

These keep teams fixed and change the player, or cross the two.

- P94 · [Does the best team stay best when a better player uses it?](p94.md)
- P96 · [Does a trained judge of positions make a better player?](p96.md)
- P97 · [Does choosing teams with a stronger player find a stronger team?](p97.md)
- P110 · [Can evolution find better teams than we wrote?](p110.md)
- P121 · [Can a language model improve a battle player by rewriting its code?](p121.md)
- P100 · [Can a player who looks ahead use the same teams better?](p100.md)
- P55 · [Is a trio good because of the team, the player or the matchup?](p55.md)
- P91 · [Where did the simulated Tower teams lose?](p91.md)
- P95 · [Would a different opponent program change which team I take?](p95.md)
- P92 · [Would a smarter first turn win longer streaks?](p92.md)
- P70 · [Correcting the estimates helps modestly on the same broad builds](p70.md)
- P63 · [One versus two completed search layers](p63.md)
- P64 · [Guided policy search did not establish better Tower transfer](p64.md)
- P61 · [Evolving the program that chooses a move](p61.md)
- P60 · [A neural estimate of action value](p60.md)
- P59 · [Full-information opening lookahead with a fixed continuation](p59.md)
- P58 · [Can one learned player handle four generations?](p58.md)
- P41 · [Does remembering attacks help this trio?](p41.md)
- P42 · [More support moves did not establish better play](p42.md)
- P44 · [Would Reflect have saved the game?](p44.md)
- P45 · [Later choices can change the ending in either direction](p45.md)
- P15 · [Which attack gives Horsea the best chance to win?](p15.md)
- P15 · [Do the better moves survive Emerald's own trainer AI?](p15-rematch.md)
- P68 · [Useful ordering can coexist with flat and overconfident predictions](p68.md)
- [Can a model improve the battle player?](player-research.md)

## How should a search look for teams?

These compare search methods. The teams they find carry the player limits above.

- Start here, one table for every test below · [When should we mate two Tower teams?](evolution-research.md)
- A simulation, before spending battles · [Should teams evolve by playing knockouts against each other?](search-design.md)
- P98 · [How much can we improve a starting trio?](p98.md)
- P101 · [Which teams last longer with look-ahead?](p101.md)
- P102 · [Can a higher IV or more training cost a win?](p102.md)
- P103 · [How much of each parent survives an edit?](p103.md)
- P104 · [Does inheriting a mate preference help?](p104.md)
- P105 · [Which children do fixed positions rule out?](p105.md)
- P106 · [What happens when all six IVs vary together?](p106.md)
- P107 · [Can more choices improve the next team?](p107.md)
- P107 · [What if each team only gets one chance to win a tie?](p107-unique.md)
- P108 · [Does wider crossover help after three generations?](p108.md)
- P111 · [Refine a parent or try another offspring?](p111.md)
- P112 · [Can an evolution strategy improve an EV spread?](p112.md)
- P113 · [Which IV combinations should a model test next?](p113.md)
- P114 · [Can a learned score guide discrete edits?](p114.md)
- P115 · [Can evolved rules improve the same player?](p115.md)
- P116 · [Does keeping specialists help?](p116.md)
- P117 · [Is sampling better than taking the model’s top four edits?](p117.md)
- P118 · [Can past teams guide the next IV edit?](p118.md)
- P76 · [Did mating help?](p76.md)
- P77 · [Should teams inherit how often and how far to mutate?](p77.md)
- P78 · [Did mating still help on 200 fresh opponent lists?](p78.md)
- P79 · [Should a specialist get a chance to be a parent?](p79.md)
- P72 · [Does a larger pool of parents help?](p72.md)
- P73 · [Spend 61 builds on a bigger population or more generations?](p73.md)
- P46 · [Does evolution beat equal-budget random teams?](p46.md)
- P43 · [Optimizing trios under generations one through four](p43.md)
- P47 · [When nobody survives, the curve stops measuring later opponents](p47.md)
- P49 · [Does a moving practice opponent make a better challenger?](p49.md)
- P50 · [Does a long run resemble the average across populations?](p50.md)
- P65 · [Matching mutation activity leaves the advantage uncertain](p65.md)
- P51 · [How much can the same trio change?](p51.md)
- P52 · [One edge of the loop depends strongly on team order](p52.md)
- P48 · [A good field score can hide a bad direct matchup](p48.md)
- [Which teammates should breed?](mating.md)
- [What changed after six generations?](dome.md)
- P9 · [Do the overnight races measure team strength?](p9-audit.md)
- P11 · [How often could the 100-turn limit change selection?](p11-selection-audit.md)
- P82 · [P82 measurement record](p82.md)

## Other places to battle

- [Frontier rules and validation targets](frontier-rules.md)

## The type chart and modern teams

These use the type chart, damage models or Generation 9 teams, not the Tower.

- [The type chart and its typings](chart.md)
- [The chart as a game](games.md)
- [How much of the chart is a ranking](ranking.md)
- [The chart as a game, generation by generation](generations.md)
- [Does the equilibrium predict what people play?](usage-test.md)
- [Usage tells us who is on the team](weighted-chart.md)
- [The best starter changes when the comparison list changes](score-sensitivity.md)
- P1 · [Does the equilibrium predict what people play?](p1.md)
- P2 · [Archived battles: switching and a fixed challenger](p2.md)
- P2 · [P2 damage disagreement investigation](p2-forensics.md)
- [The best team of six](team-study.md)
- [Teams of six at five levels of detail](teams.md)

`teams.md` is written by `teams.py` and `weighted-chart.md` by
`weighted_chart.py`.
Local run records and plans are in the [study log](frontier-studies.md) and its
[receipts](frontier-receipts.json).
