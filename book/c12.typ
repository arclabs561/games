#import "design.typ": *
#show: study
#set text(size:11pt)
#set par(leading:.45em, spacing:.8em)
#start(12, "Peggle", "Who shoots first?")

Your friend just won the first duel. You agree that the winner of each game takes the first shot in the next one. Could that courtesy turn one win into eight in a row?

In Peggle, you aim a ball from the top of a board and watch it bounce among colored pegs. The orange pegs are the targets. In Peggle Deluxe's duel mode, two people take turns shooting on the *same board*. Each begins with six balls. Your shot changes what your friend can aim at next.

Missing every orange peg costs a quarter of your score. Clearing the last orange peg starts a bonus round and ends the duel. Otherwise it ends when both players run out of balls. The higher score wins. We will ignore tied scores.

Suppose the first shooter wins seven times in ten, whoever it is. Your friend has *already won once*. With fresh duels the chance of seven more wins in a row is $0.7^7$, about 8%. We’ll come back to that assumption.

Try a separate experiment. Start from scratch and toss a fair coin for the first shot each time. Write $p$ for your chance of winning a duel. We call you better when $p > 0.5$. Assume for now that this chance stays fixed and the duels are independent.

#ask[You play ten duels and win six. Can you be 95% sure you’re the better player?]

Before playing, give every win rate from 0 to 1 equal weight. That is a *uniform prior*.

#turn(title: "What six wins buy")

For a proposed win rate $p$, six wins and four losses have likelihood proportional to $p^6(1-p)^4$. Multiply the prior by this factor and rescale the total area to one. The result is the *posterior*, our distribution for $p$ after the games.

The chance that you are better is the share of that area to the right of one half.

$ P(p>1/2 | 6 " wins, " 4 " losses") = 743/1024 approx 72.6%. $

Here is a way to see why a coin count answers it. Choose eleven points independently and uniformly between 0 and 1. Designate one point as $p$. The other ten represent duels, each a win when its point lies to the left of $p$. Six wins make $p$ the seventh point from the left.

#block(inset:8pt,fill:tint)[
#align(center)[#grid(columns:(1fr,)*11,align:center,row-gutter:4pt,
..range(11).map(i=>if i==6 {text(fill:sea,size:14pt)[$p$]} else {text(size:14pt)[•]}),
..range(11).map(i=>if i in (0,6,10) {text(size:10pt,("1st","7th","11th").at(if i==0 {0} else if i==6 {1} else {2}))} else {[]}))]]
#caption[Six points precede $p$. The seventh point lies beyond one half exactly when at most six of the eleven points fall below one half.]

Each point falls below one half like a fair coin landing heads. Thus the desired probability is the chance of at most six heads in eleven flips. Of the 2,048 possible strings of heads and tails, 1,486 qualify. That gives the same fraction.

#turn(title: "Let both friends have a turn")

Four straight wins give you a posterior chance of 31 out of 32, or 96.9%, of being better. You announce victory. Your friend insists on playing on and wins the next eleven duels.

#align(center)[#text(fill:sea,weight:"bold")[W W W W] #text(fill:rust,weight:"bold")[L L L L L L L L L L L]]
#caption[Your results in order. The first verdict favors you. The later verdict favors your friend.]

After four wins and ten losses, your friend's chance of being better is 94.1%. One more loss raises it to 96.2%. Both of you have now passed 95% in the same continuing series. Checking every sequence through fourteen duels shows that fifteen is the shortest possible reversal.

This does not make the two posterior calculations contradictory. They use different evidence. But it should make us careful about a promise to “keep playing until someone is 95% sure.”

To test that promise, we change experiments. We now *impose* $p=0.5$ and generate independent fair duels. We still calculate the friends' posteriors using the uniform prior. Equal skill is the truth of this test, not the prior used by the friends.

Among such series of 100 duels, at least one friend crosses 95% with probability 52.8%. Both cross at different times with probability 1.25%. These are exact path counts, collected by a dynamic program. They are not the chance that any particular posterior verdict is wrong.

#ask[If a procedure keeps looking for a convincing streak, should its guarantee describe one look or the whole evening?]

#turn(title: "The winner starts again")

We guessed that the first shooter wins 70% of duels. Nobody measured it here. Even the direction is worth checking. Going second might leave you an easy shot at the last orange peg.

#ask[Let the winner shoot first next time. What’s the chance that one friend wins all eight opening games?]

Either friend can win the first. That player starts every remaining game of a sweep. With fresh duels the chance is
$ 0.70^7 approx 8.24%. $

Now pick the board and characters and toss a fresh fair coin for the first shot. If the same starting advantage applies to both players, each has half of 70% plus half of 30%, or 50%. That holds after every score.

With coin tosses the sweep chance is $0.50^7$, under 1%. Changing who starts makes a sweep more than ten times as likely, with no change in anyone’s skill.

Try a rematch. Keep the board and characters fixed, toss for the opening shot and record who starts as well as who wins. If the stronger player always goes first, even a hundred results won’t separate the player from the privilege.

In the paper, how often does the stopping rule declare a winner between equals?

#caption[Sources. PopCap’s Peggle Deluxe readme (2008) supplies the duel rules but leaves the first shooter unspecified. The Peggle paper proves the coin identity and checks stopping calculations by exhaustive short sequences. The reader study supplies the two-sided reversal.]
