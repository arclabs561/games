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

#turn(title:"Six secrets, six replies")
I’d play *1161*. We’ve already proved it wrong. Here are the six replies it can earn.

#align(center)[#table(columns:(auto,auto,auto), [Secret],[Right place],[Color only], [1364],[2],[0], [1634],[1],[1], [1661],[3],[0], [2453],[0],[0], [3155],[1],[0], [6116],[1],[2])]

Every reply is different. If you hear one right place and two color only, for example, the answer must be 6116. You can play it on your final turn.


Could a surviving secret do as well? Watch *1364* and *1634*. They swap the middle pegs. Of the other four guesses, 1661 gets one middle peg right either way. The other three get neither. The ends stay put and the color counts don’t change. You can’t tell the twins apart.

Guess one of the twins instead. Against 2453 and 3155 you’ll hear the same reply, zero right and two color only.

There are 58 guesses that guarantee a win in two turns. Every one has already been ruled out as the answer.

#ask[Suppose you have only one turn left and the six secrets are equally likely. What chance does 1161 give you? What chance does 1364 give you?]
