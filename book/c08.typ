#import "design.typ": *
#show: study
#set text(size:11pt)
#set par(leading:.45em,spacing:.75em)
#start(8,"Codenames","Can we play it safe?")

Twenty-five word cards lie between two teams. Each spymaster sees a secret key showing which words belong to each team, which are neutral, and which hides the assassin. Teammates see only the words.

A spymaster gives a one-word clue and a number. “Planetary, three” asks you to connect three words to *planetary*. Your team may stop after a correct guess, or continue up to one guess beyond the number. A wrong pick ends the turn. The assassin ends the game in a loss. Find all your words first to win.

Six words from one studied board:

#align(center)[#table(columns:3, [#text(weight:400)[ROSE]],[#text(weight:400)[MOON]],[#text(weight:400)[CAMERA]], [EARTH],[COFFEE],[BALL])]

#ask[For “planetary, three,” which words would you touch? Where does the clue stop feeling convincing?]

All five words except COFFEE belong to our team. COFFEE is the assassin. EARTH and MOON fit readily. BALL asks more of your partner. The other nineteen words could tempt a guesser too. We can’t pick the best clue from these six alone.


#turn(title:"One more word can buy a turn")
A safe clue finds one word. A gamble finds two with probability ¾, or one of ours and one of theirs with probability ¼. These are assumed odds. Score +1 for ours and −1 for theirs. The gamble averages 1.5 and the safe clue earns 1. Neither hits the assassin.

From the next turn onward, suppose both teams find two words per turn, or finish if fewer remain. They go next. Try the safe clue with four words each, then with five.

#align(center)[#table(columns:(auto,auto,auto), [After whose turn?],[Start at 4],[Start at 5], [Our safe clue],[3 / 4],[4 / 5], [Theirs],[3 / 2],[4 / 3], [Ours],[1 / 2],[2 / 3], [Theirs],[1 / 0],[2 / 1], [Ours],[—],[0 / 1])]
#caption[Each pair gives our words left / their words left. Stop when either reaches zero.]

Safe loses from four but wins from five. The gamble wins with probability ¾ in either position. So the preferred clue reverses, although its average turn score does not change.


The arithmetic is a race between whole turns. Divide the words left on each side by two and round up. That’s how many turns each team still needs. They move next, so a tie favors them. Moving from four words to five raises their required turns from two to three. Moving from three to four does not.

#ask[Try six and seven words each. Does the same reversal return?]
