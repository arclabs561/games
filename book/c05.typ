#import "design.typ": *
#show: study
#set text(size:11pt)
#set par(leading:.45em,spacing:.75em)
#start(5,"Mastermind","A guess that cannot win")

One player hides four colored pegs in a row. The other guesses a row of four. There are six colors, and repeats are allowed. After each guess, the setter reports how many pegs have the right color in the right place, then how many others have the right color in a different place.

The reply does not identify which pegs earned it. Each hidden peg can count only once. Four right-place matches win.

We will write colors as the digits 1 through 6. A repeated digit means two pegs of the same color.


Imagine you have made three guesses.

#align(center)[#table(columns:(auto,auto,auto), [Guess],[Right place],[Color only], [1123],[1],[1], [1415],[1],[1], [1256],[1],[1])]

Only six secrets fit all three replies.

#align(center)[#text(size:15pt)[1364 · 1634 · 1661\ 2453 · 3155 · 6116]]

You have two guesses left. A tempting move is to pick one of these six. It might win immediately.

#ask[What would a guess need to tell you if it fails? Could a row you already know is wrong be more useful?]

#turn(title:"Spend a guess to buy certainty")
Try *1161*. It cannot be the secret. But compute its reply against each of the six possibilities.

#align(center)[#table(columns:(auto,auto,auto), [Secret],[Right place],[Color only], [1364],[2],[0], [1634],[1],[1], [1661],[3],[0], [2453],[0],[0], [3155],[1],[0], [6116],[1],[2])]

Every reply is different. If you hear one right place and two color only, for example, the answer must be 6116. You can play it on your final turn.


A guess is doing two jobs. It tries to finish the game, and it asks a question about the hidden row. Here the best question gives up any chance of an immediate win.

What if you guess a surviving secret instead? Each of the six possible choices leaves at least one reply shared by two other secrets. On that branch, your last guess becomes a gamble. Try 1364 against 2453, 3155 and 6116. All three replies are identical.

This is a particular position, not advice to avoid possible answers on every turn. Often the chance of winning now is worth taking. The useful question is what your reply will leave you able to do next.

#ask[With only one guess left, would 1161 still help? What changed—the possible secrets, or the value of information?]
