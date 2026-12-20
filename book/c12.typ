#import "design.typ": *
#show: study
#set text(size:11pt)
#set par(leading:.45em, spacing:.8em)
#start(12, "Peggle", "Who shoots first?")

Your friend just won the first duel. You agree that the winner of each game takes the first shot in the next one. Could that courtesy turn one win into eight in a row?

In Peggle, you aim a ball from the top of a board and watch it bounce among colored pegs. The orange pegs are the targets. In Peggle Deluxe's duel mode, two people take turns shooting on the *same board*. Each begins with six balls. Your shot changes what your friend can aim at next.

Missing every orange peg costs a quarter of your score. Clearing the last orange peg starts a bonus round and ends the duel. Otherwise it ends when both players run out of balls. The higher score wins. We will ignore tied scores.

Suppose the first shooter wins seven times in ten, whoever it is. Your friend has *already won once*. If the streak continues, how many more times will you get the first shot?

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

Start over. You win four in a row. You’re now 97% sure you’re better. Would you risk 30 points to gain one on the next duel?

I wouldn’t. Your chance of winning next is $5/6$, the average of $p$ after four wins. The offer is worth $5/6 - 30/6 = -25/6$ points. Risk five to gain one and it’s fair.

#turn(title: "Two verdicts in fifteen games")

After those four wins, your chance of being better is exactly 31 out of 32 under our model. Suppose you lose the next eleven duels.

#align(center)[#text(fill:sea,weight:"bold")[W W W W] #text(fill:rust,weight:"bold")[L L L L L L L L L L L]]
#caption[Your results in order. The first verdict favors you. The later verdict favors your friend.]

After four wins and ten losses, your friend's chance of being better is 94.1%. One more loss raises it to 96.2%. Both of you have now passed 95% in the same continuing series. Checking every sequence through fourteen duels shows that fifteen is the shortest possible reversal.

#ask[Suppose you and your friend are equally good and agree to stop as soon as either of you is 95% sure. How often will you stop within 100 games?]

Generate independent duels with $p=0.5$. Neither player knows that value. After each game both update their estimates from the uniform prior.

Counting the possible records gives a 52.8% chance of stopping within 100 games. If you keep playing through game 100, there’s a 1.25% chance you’ll both have crossed 95% at different times.

We fixed the players’ chances at one half. That tells us how often the rule picks a winner between equals. To find the fraction of verdicts that are wrong across many pairs of friends, we’d also need to know how often their skills differ and by how much.

#turn(title: "The winner starts again")

During your friend’s streak you never shoot first. Let’s keep our hypothetical 70% chance for the starter. Even the direction is worth checking. Going second might leave you an easy shot at the last orange peg.

#ask[How much more likely is a sweep of eight duels if the winner starts again than if you toss for the first shot each time?]

Either friend can win the first. That player starts every remaining game of a sweep. With fresh duels the chance is
$ 0.70^7 approx 8.24%. $

Now pick the board and characters and toss a fresh fair coin for the first shot. If the same starting advantage applies to both players, each has half of 70% plus half of 30%, or 50%. That holds after every score.

With coin tosses the chance is $0.50^7$, about 0.78%. Letting the winner start makes a sweep more than ten times as likely, with no change in anyone’s skill.

Try a rematch. Keep the board and characters fixed, toss for the opening shot and record who starts as well as who wins. If the stronger player always goes first, even a hundred results won’t tell you how much of the advantage came from going first.

The paper asks how to limit the chance of ever picking a winner between equals to 5%.

#caption[Sources. PopCap’s Peggle Deluxe readme (2008) supplies the duel rules but leaves the first shooter unspecified. The Peggle paper proves the coin identity and checks stopping calculations by exhaustive short sequences.]
