#import "design.typ": *
#show: study
#set text(size:11pt)
#set par(leading:.45em,spacing:.75em)
#start(8,"Codenames","Can we play it safe?")

Twenty-five word cards lie between two teams. Each spymaster sees a secret key showing which words belong to each team, which are neutral, and which hides the assassin. Teammates see only the words.

A spymaster gives a one-word clue and a number. “Planetary, three” asks you to connect three words to *planetary*. Your team may stop after a correct guess, or continue up to one guess beyond the number. A wrong pick ends the turn. The assassin ends the game in a loss. Find all your words first to win.

Here are six of the words on one board.

#align(center)[#table(columns:3, [#text(weight:400)[ROSE]],[#text(weight:400)[MOON]],[#text(weight:400)[CAMERA]], [EARTH],[COFFEE],[BALL])]

#ask[For “planetary, three,” which words would you touch? Where does the clue stop feeling convincing?]

EARTH and MOON are ours. So are BALL, ROSE and CAMERA. COFFEE is the assassin. After EARTH and MOON, is “round like a planet” enough reason to touch BALL? There are nineteen other words you can’t see here.


#turn(title:"One more word can buy a turn")
Try a simpler race. A safe clue finds one word. A gamble finds two of ours with probability ¾, or one of ours followed by one of theirs with probability ¼. Assume neither hits the assassin. Score +1 for ours and −1 for theirs. The gamble averages 1.5 and the safe clue earns 1.

From the next turn onward, suppose both teams find two words per turn, or finish if fewer remain. They go next. Try the safe clue with four words each, then with five.

#align(center)[#table(columns:(auto,auto,auto), [After whose turn?],[Start at 4],[Start at 5], [Our safe clue],[3 / 4],[4 / 5], [Theirs],[3 / 2],[4 / 3], [Ours],[1 / 2],[2 / 3], [Theirs],[1 / 0],[2 / 1], [Ours],[—],[0 / 1])]
#caption[Each pair gives our words left / their words left. Stop when either reaches zero.]

The gamble wins whenever we find two. On a miss both teams have three left, or both have four. They go first and finish first. So the gamble wins ¾ of the time either way.

The safe clue loses from four but wins from five. Our opponents need an extra turn to find a fifth word. We’ve already found one, so our fourth word still fits into two turns.

#ask[Try six and seven words each. Does the same reversal return?]
