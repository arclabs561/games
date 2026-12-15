# Five puzzles to try

Pick a move before opening the hint. Each puzzle gives you the rules and the position. The answer leads into the study.

## Erase

### Which nine should you use?

Pair two cards that add to ten. Cross out both if they’re in your hand. Use a card from the center and only yours disappears. The center card stays in play.

```text
Your hand   1  2  3  4  7  8  9
Center      6  7  8  9
```

Play your 1. Both nines make ten with it. Which one lets you finish with an empty hand?

<details>
<summary>Hint</summary>

Look at the 9 in your hand. What else could erase it?

</details>

<details>
<summary>Answer</summary>

Use your own 9. Take 2 and 8, then 3 and 7. The center 6 takes care of your 4. You finish with nothing left.

Use the center 9 instead and you strand your own 9. It needed the only 1 on the table.

That gives a rule for every deal. Take pairs from your hand first. If a center card could have erased one member of a pair, it can still erase any spare copies afterward. No other number needs that partner. The argument works separately for each pair that makes ten.

Now allow larger groups that add to ten. With **1, 2, 7, 9** and no help from the center, taking 1 and 9 still erases two cards. Can you erase three instead? Try 1 + 2 + 7. The argument for taking pairs first depended on each card having only one possible partner value.

[Back to the seven cards, with four fives in the center](erase/classroom.md#now-allow-more-arithmetic)

</details>

## Boggle

### Can the dice spell CUPCAKE?

In Boggle a word follows a path through neighboring dice. Each die shows one face and you can use it only once. With the New Boggle set you can spell CUP on one shake and CAKE on another.

Each group lists the six faces of one die. Qu occupies a single face. You can turn the dice any way you like and put them anywhere. Can you make the whole word?

```text
AAEEGN  ABBJOO  ACHOPS  AFFKPS
AOOTTW  CIMOTU  DEILRX  DELRVY
DISTTY  EEGHNW  EEINSU  EHRTVW
EIOSST  ELRTTY  HIMNQuU HLNNRZ
```

<details>
<summary>Hint</summary>

Start with the two Cs. Where will the P and the K go?

</details>

<details>
<summary>Answer</summary>

Both Cs are forced. They use ACHOPS and CIMOTU. That leaves just AFFKPS for both P and K. You can have either letter, never both.

Counting a letter at a time misses the shortage. Even **any three** of C, C, P and K fit. Only when you ask for all four do you run out of dice.

Hall’s marriage theorem says that if every group of letter positions has at least as many available dice as positions, you can always give each position its own die. Then lay them in a snake across the board.

The classic dice can spell CUPCAKE. Read the bold faces on these seven different dice.

AA**C**IOT · GILR**U**W · EHIN**P**S · A**C**DEMP · **A**BILTY · D**K**NOTU · **E**EFHIY

[The cube test and the two editions](boggle/README.md#can-cup-and-cake-share-their-dice)

</details>

## FreeCell

### Should the 3♦ go home?

Play FreeCell with one spare cell. Build columns downward in alternating colors and send cards home by suit, starting at the ace. A card sent home cannot return. In this position from deal 5319, nine cards have gone home. The free cell is empty. The last card in each column is exposed.

```text
 J♣  J♥  5♣  4♦  4♣  J♦  Q♠  A♣
 6♠  8♣  K♥ 10♣ 10♥  8♦  7♠  Q♥
 6♥  9♣  8♠  9♠  4♠  8♥  7♣  9♥
 5♦ 10♦  7♥  J♠  6♦  3♦  K♠  K♦
 5♥  9♦  Q♦  2♣  3♣   ·  K♣  7♦
 Q♣  6♣   ·   ·   ·   · 10♠   ·
  ·  5♠   ·   ·   ·   ·   ·   ·
```

The 3♦ can go home on the 2♦. Would you send it, or move the 2♣ onto it?

<details>
<summary>Hint</summary>

Sending a card home also removes a place where another card could stand.

</details>

<details>
<summary>Answer</summary>

Keep the 3♦ and put the 2♣ on it. You can still win. Sending the 3♦ home loses the game. An exhaustive search reaches only twenty positions from there. In all twenty, the ace of clubs stays buried at the top of the diagram. No club can go home.

The red three has two jobs. It is a card you eventually need to clear, and a temporary support for a black two. The single spare cell cannot replace every support you remove. In the winning line, that temporary parking spot frees the jack of spades to move onto the queen of diamonds. [Keller’s FAQ](https://www.solitairelaboratory.com/fcfaq.html) records the deal.

[The deal and its checked continuations](freecell/README.md#can-sending-a-card-home-lose-the-game)

</details>

## Mastermind

### Which word guarantees a win in three guesses?

One of these six words is the password. Guess a word from the list. You learn how many letters are in the right positions. For instance, CARD and MARE agree on A and R, so the reply is 2.

```text
NAIL  CARD  DOVE
WALK  MARE  TAPE
```

You get three guesses and must actually say the password. You can use a word even after ruling it out. Start with CARD or MARE? CARD gives four possible replies. MARE gives only three.

<details>
<summary>Hint</summary>

Suppose the reply is 1. In each case, write down the three words that survive. Try NAIL next.

</details>

<details>
<summary>Answer</summary>

Start with **MARE**. A 4 wins. A 2 leaves CARD and TAPE, so you can try both. A 1 leaves NAIL, WALK and DOVE. Guess NAIL. The replies are 4, 1 and 0 respectively. You can always finish.

After **CARD** gets a 1, the three survivors are NAIL, WALK and TAPE. Any two agree only on the A. Try one and a miss leaves two words for your last guess. None of the other three guesses can separate NAIL from WALK. You cannot guarantee a win.

Three possibilities can be as good as solved or already too many. On a simulated twenty-word Fallout 3 screen with four guesses, the same trap costs one password. WEEP gives four possible replies and can solve fifteen passwords. AGAS gives three and can solve sixteen.

[What happens on larger screens](mastermind/results/first-guess.md#four-guesses-on-simulated-screens)

</details>

## Egyptian Ratscrew

### Can all three players stay in forever?

Take turns laying cards on one pile, starting with player 1. Read each hand from the left. A jack gives the next player one card to answer with another jack. A reply passes the challenge on. If the reply fails, the last player to lay a jack takes the pile, puts it under their hand in play order and leads again.

```text
Player 1   J  4  5
Player 2   2  J  6
Player 3   3  J  7
```

A pair or a sandwich (like 5, J, 5) lets anyone slap and take the pile. Can you predict the winner before the first slap?

<details>
<summary>Hint</summary>

Player 1 takes J, 2. Write down the hands now and again after the next three piles. Where are the jacks?

</details>

<details>
<summary>Answer</summary>

Nobody wins. Nobody even gets a chance to slap.

| Player | After the first pile | Three piles later |
|---|---|---|
| 1 | 4 5 J 2 | 2 7 J 4 |
| 2 | J 6 | J 3 |
| 3 | 3 J 7 | 6 J 5 |

The three piles were **4 J 3**, **6 J 5** and **7 J 2**. Each player took one. Player 1 leads again. In the first column, exchange 2 with 4, 3 with 6 and 5 with 7. Now the two columns agree.

Changing the names of ordinary ranks preserves every match and challenge. The next three piles must therefore carry out the same exchanges again. Each exchange undoes itself. The whole position is back. Whether a full deck can trap players forever still needs a proof or an example.

[What changes when a slap is possible](egyptian_ratscrew/README.md#when-does-a-third-player-change-the-answer)

</details>

# Worked examples

Try reconstructing a missing piece of information in Spot It, changing the deadline in Hanabi or putting a price on a landing in EV Nova.

## Drive Ya Nuts

### Which piece can never go in the middle?

Fit six hexagons around a seventh so that touching edges show equal numbers. You may rotate a piece but cannot turn it over. Read each piece counterclockwise, starting at 1.

```text
A   1 2 3 4 5 6
B   1 2 3 5 6 4
C   1 2 3 6 4 5
D   1 2 4 5 6 3
E   1 2 5 6 4 3
F   1 4 5 6 2 3
G   1 6 4 5 2 3
```

This set has twenty solutions, counting rotations of the whole puzzle as the same. Can the tidy piece A be the center of even one?

<details>
<summary>Hint</summary>

Put A in the middle. The neighbors facing its 3 and 4 have to touch each other, too. Which edges meet?

</details>

<details>
<summary>Answer</summary>

A can never be the center. On the piece facing 3, the edge touching the next neighbor carries the number immediately **before 3**. On the piece facing 4, the corresponding edge carries the number immediately **after 4**.

![The two neighbors of A at its 3 and 4 corner would have to match an even edge with an odd edge.](drive_ya_nuts/figures/center-obstruction.svg)

Check pieces B through G. The number before 3 is always even. The number after 4 is always odd, including the 1 that follows 4 on piece B. The two edges can never match.

An exhaustive search gives three solutions each with B, C, D or F in the middle and four each with E or G. A single corner explains why A gets none.

[The twenty arrangements and a second forbidden corner](drive_ya_nuts/README.md#twenty-solutions-yet-one-nut-cannot-be-the-center)

</details>

## Spot It

### Can the cards correct a mistake?

Every Spot It card has eight pictures. Any two cards share exactly one. Someone misread one picture while transcribing [55 scanned cards](https://www.kaggle.com/datasets/grouby/dobble-card-images). Here are five comparisons from that first reading.

| Cards | Pictures they share |
|---|---|
| 6 and 50 | One-way sign and lightbulb |
| 11 and 50 | Lightbulb and target |
| 50 and 51 | None |
| 50 and 52 | None |
| 51 and 52 | Snowman |

Which card needs fixing? What picture should replace what?

<details>
<summary>Hint</summary>

Which card is in every broken pair? Find one picture whose removal repairs both double matches.

</details>

<details>
<summary>Answer</summary>

Card 50 is in all four broken pairs. Only the lightbulb appears in both double matches. Remove it. Now one picture must give card 50 a match with both 51 and 52. The only picture they share is the snowman.

That single change repairs twelve pairs across all 55 cards. Seven had matched twice and five had lost a match. Zoom in on the scan and you can see the carrot nose.

**Can you fix three mistakes?** Two cards are missing from a set of 57. Each of 57 pictures appears eight times in the set. Each pair of pictures occurs together once.

Keep the card numbers and picture names fixed. Two repairs costing at most three substitutions each would share at least 49 intact cards. Those force all 57.

Pick a missing card. At most seven others are missing. Each meets it in just one picture, so some picture X still appears seven times. Find X by counting. Its seven cards show 49 different companions. The remaining seven must go with X. Repeat.

In that set, switching one card for another costs seven changes. The repairs have only six between them. The answer is unique.

**Four can tie.** Keep 54 cards. Take two unused cards A and B. Copy their common picture, three more from each and one on neither. Either repair costs four. A closer repair would keep 51 or more intact cards, forcing the same set. A third card could keep at most one picture from A, one from B and the outsider.

[What if you lose a card as well?](spot_it/results/observed.md#what-if-a-card-is-missing-too)

</details>

## Cannonballs

### Can both stacks spread into squares?

Stack balls in rectangular layers. Going up one layer shortens both sides by one ball. Stop when the shorter side reaches one.

| Base | Balls in successive layers | Total |
|---|---|---:|
| 4 by 11 | 44 + 30 + 18 + 8 | 100 |
| 5 by 8 | 40 + 28 + 18 + 10 + 4 | 100 |

Either stack spreads out into a square ten balls across. The first base is seven longer than it is wide. The second is three longer. Can you choose **one common difference** that lets a four-layer stack and a five-layer stack each spread out into a square? The two squares can be different sizes.

<details>
<summary>Hint</summary>

Start with square bases. Widening each layer by one column adds ten balls to one stack and fifteen to the other. What multiple of five can be a square?

</details>

<details>
<summary>Answer</summary>

No difference works. The square bases give 16 + 9 + 4 + 1 = 30 balls and 25 + 30 = 55 balls. With a difference of $d$, the totals become $30+10d$ and $55+15d$. Both are multiples of five. For either to be square, its side must be divisible by five, so the total must be divisible by 25.

Add the totals. You get $85+25d$, ten more than a multiple of 25. Widening both stacks adds exactly 25 balls each time. The same ten balls will always be left over.

[What changes with a seventh layer](cannonballs/README.md#two-piles-of-100)

</details>

## Hanabi

### Can you finish a game with only three cards?

Try a tiny solo version of Hanabi. There is one color and three cards, numbered 1, 2 and 3. Play them in that order. Your hand holds two cards. Each time you play, draw a replacement if one remains. Drawing the final card leaves you one last turn.

The deck starts **2, 1, 3**. Your opening hand is 2 and 1. You know exactly what is coming. Can all three cards reach the table?

<details>
<summary>Hint</summary>

Count the turns left after playing the 1.

</details>

<details>
<summary>Answer</summary>

Playing 1 draws 3 and starts your last turn. You can play 2, then the game ends with 3 still in hand. Discarding or wasting a turn cannot help.

Remove the deadline and the same order works. Hold 2 aside, play 1, release 2, then play 3. This is the trap in applying a [published solitaire result](https://arxiv.org/html/1603.01911v3) to the game at the table. Its player can store the 2 and play directly from the deck with no final countdown. Even with every card visible, a deadline changes which deals can be finished.

Now bring back a partner. You have 24 points and one turn. You need the blue five. Can a perfect memory of the game tell you where it is? In one legal example, all 120 orders of your last five cards fit everything you saw. Each slot wins in 24 of them. Picking a slot uniformly guarantees one chance in five. Earlier hints could have changed that predicament.

[One turn too late to ask](hanabi/results/forced-choice.md)

</details>

## Tenzi

### How much thinking can a better dice strategy afford?

Roll ten dice until they all match. You keep four sixes. On the next roll, five of the other dice show twos. Switch to twos and you have five matches. Keeping the largest group minimizes the average number of rolls. The alternative here is to choose the most common face on roll one and stick with it.

Now suppose watching for a switch makes each roll take 1% longer. Does that small delay undo the advantage over keeping your first chosen face?

<details>
<summary>Hint</summary>

Switching averages 15.294 rolls and sticking averages 15.348 rolls. Compare their finishing times.

</details>

<details>
<summary>Answer</summary>

Yes. At one second per ordinary roll, the switching strategy would take about 15.45 seconds. Keeping the first face takes about 15.35 seconds. Roughly 0.35% extra time per roll already cancels the saving.

The rare switch is mathematically worth taking when it is free. Whether noticing and making it improves your play depends on your hands and eyes. This comparison concerns average finishing time. Winning a particular race also depends on the opponent's finish.

[When keeping two pairs can help](tenzi/README.md#when-two-faces-help)

</details>

## Yahtzee

### Does a fair game give you a 50% chance to win?

Give two players independent dice and the same strategy. Neither has an advantage. Must each win exactly half the games?

Then try a numerical version. Your opponent has finished on 250. With the strategy that maximizes your average score, the chance of reaching at least 250 is 48.3683%. The chance of finishing on exactly 250 is 0.8604%. What is your chance of winning outright?

<details>
<summary>Hint</summary>

A tie takes one game away from both players’ win counts.

</details>

<details>
<summary>Answer</summary>

Your chance of beating 250 is 47.5079%. Subtract the games that finish on 250. In the identical-player contest, the players share the remaining wins equally. Each wins half of one minus the tie probability.

Awarding half a point for a tie restores an average of one half for each identical player. Counting outright wins gives a smaller number. The distinction changes how to read a published result. [Glenn’s Table IV](https://vigir.missouri.edu/~gdesouza/Research/Conference_CDs/IEEE_SSCI_2007/CI%20and%20Games%20-%20CIG%202007/data/papers/CIG/S001P018.pdf) labels its figures as strictly above the target. Ten of its twelve rows fit the calculation that includes ties. The other two remain unexplained.

[The score distribution and the published comparison](yahtzee/results/optimal.md#does-beating-a-score-include-a-tie)

</details>

## EV Nova

### Can a route beat 217 credits per jump without jumping?

In Escape Velocity Nova, buy Equipment at Port Kane and sell it at Altia for 247 more credits per ton. Bring Medical Supplies back for another 187. Two jumps earn 434 credits per ton, averaging 217 per jump.

Two stations in one system offer a circuit. Ver'ar Shan and Ver'ar Sho earn 334 credits per ton without a jump. What happens to the comparison?

<details>
<summary>Hint</summary>

You still have to travel between the stations and land.

</details>

<details>
<summary>Answer</summary>

Repeat the local circuit ten times and you earn 3,340 credits per ton. Add a trip out and back. You can keep adding profitable laps without changing the two jumps in the denominator. If you can repeat those trades indefinitely, even routes with a positive jump count have no best rate.

Give each landing the cost of one jump. The local circuit now costs two units and earns 167 credits per ton per unit.

The original trip now earns 434 / 4 = 108.5 per unit, so the local trip wins. Make a landing cost four jumps and the original earns 434 / 10 = 43.4 against 334 / 8 = 41.75. The better of these two routes depends on how long it takes to land.

[Routes and the cost of landing](ev_nova/README.md#ev-nova-what-is-the-best-route)

</details>

## Maps

### Which book belongs in the middle?

Arrange three books so that the changes in color between neighbors add up to as little as possible. Which cover would you put in the middle by eye?

![Three covers in midnight blue, black and dark slate gray.](maps/figures/three-covers.svg)

A color formula called Oklab gives the three pair differences as 0.322, 0.405 and 0.181. They correspond to black–blue, black–gray and blue–gray. Which pair should never touch?

<details>
<summary>Hint</summary>

Every shelf uses two of the three pairs.

</details>

<details>
<summary>Answer</summary>

Leave out black–gray, the largest difference. Put midnight blue between the other two books. The sum is then 0.322 + 0.181 = 0.503. Reversing the shelf changes nothing.

Now switch to a formula called CIEDE2000. The same three pairs score 27.325, 24.308 and 27.230. Leave out black–blue and put dark slate gray in the middle.

![Two orders of the same books. The formulas disagree about what goes next to black.](maps/figures/shelf-distance.svg)

The choice matters even with 139 books. An order built by picking nearby colors and then reversing sections of the shelf beats the Oklab optimum when both are judged by CIEDE2000. To decide which shelf looks smoother to people, we would have to ask them.

[The two color formulas and the larger shelf](maps/results/shelf-distance.md)

</details>

## Pokémon

### What if your opponent stops flipping a coin?

Choose a defender before you see your opponent. Half the time you face a Normal type. Half the time you face Fire/Poison. Each uses only its own types. The table shows how much damage each attack does. Lower is better.

| Defender | Normal | Fire | Poison |
|---|---:|---:|---:|
| Steel/Flying | ½ | 2 | 0 |
| Electric/Flying | 1 | 1 | 1 |

Which defender takes less damage on average if the Fire/Poison player flips a fair coin to choose an attack? What if that player always picks the stronger one?

<details>
<summary>Hint</summary>

Electric/Flying always takes one. Against Steel/Flying, how often does Fire/Poison waste its turn?

</details>

<details>
<summary>Answer</summary>

Steel/Flying wins with the coin. It takes (½ + 1) / 2 = ¾. With the stronger attack it takes (½ + 2) / 2 = 1¼. Electric/Flying wins that comparison. The defenses tie when the player picks Fire three times in four.

Why include the Normal opponent? **One opponent alone could never flip the winner** under these rules. The nonzero chart values double at each step. If one defender’s worst hit is larger, it’s at least twice as large. Even averaged with zero, it still does at least as much damage as the other defender’s worst hit. The best you can do is tie.

These same winners trade places across twelve months of [Smogon team data](https://www.smogon.com/forums/threads/weighted-stats-faq.3478570/) for Generation 9 OU at the 1500 cutoff. The team lists tell us who was present. They cannot tell us which moves people used.

[The two attack policies](pokemon/results/weighted-chart.md)

</details>

## Yu-Gi-Oh!

### Can secrecy help even when you never bluff?

You want two Level 4 monsters on the table. Your opponent has one Ash Blossom to stop one effect. You activate Pot of Desires, setting aside ten cards face down to draw two. Your opponent can stop the draw or wait to stop Rescue Rabbit from bringing two Warwolves out of the deck. They cannot stop Goblindbergh from bringing a second monster out of your hand.

Two hidden hands give these chances of success.

| Your hand besides Pot | Stop the draw | Save Ash for Rabbit |
|---|---:|---:|
| Goblindbergh and three unhelpful cards | 0% | 26.89% |
| Rabbit, Warwolf and two unhelpful cards | 50.42% | 11.26% |

If the two hands are equally likely, what should the opponent do? What changes if they can see your hand?

<details>
<summary>Hint</summary>

Compare the averages of the two columns. Then try taking the smaller number in each row.

</details>

<details>
<summary>Answer</summary>

If your hand stays hidden, waiting is better for your opponent. Your chance averages 19.1% if they wait and 25.2% if they stop the draw. If they see your hand, they stop the first hand’s draw and wait against the second. Your average falls to about 5.6%.

Now shuffle one Pot, one Rabbit, two Goblindberghs, three Warwolves and 33 unhelpful cards. Consider every five-card hand containing Pot. Play a Goblindbergh pair immediately if you can. Otherwise use Pot. With this mix, the opponent should stop the draw. Even then, hiding your hand raises your chance from 7.400% to 12.779%. You gain without making a false claim.

[The card effects and exact hidden-hand calculation](yugioh/results/rabbit-ash.md)

</details>

## Codenames

### Can three guesses be better when two are worse?

Give one clue for three team words. In this miniature version, the fourth word is the assassin. Each team word earns one point. Picking the assassin costs three and ends the turn. You choose the maximum number of guesses before you know who will play.

Here are the average scores for two imaginary partners.

| Partner | Ask for one | Ask for two | Ask for three |
|---|---:|---:|---:|
| Recognizes one connection | 0.960 | −2.002 | −2.008 |
| Recognizes all three | 0.987 | 1.964 | 2.916 |

You get the first partner one time in three. Should you ask for one, two or three?

<details>
<summary>Hint</summary>

Who is still guessing when the third pick arrives?

</details>

<details>
<summary>Answer</summary>

Ask for three. Count the second row twice and divide the sum by three. For one guess that gives (0.960 + 2 × 0.987) / 3 = 0.978. With two guesses it falls to about 0.642. With three it climbs to 1.275.

The first partner usually hits the assassin on pick two. That cost has already been paid. The extra pick mostly reaches the partner who recognizes all three connections.

If you always played with either partner alone, you could stop testing higher counts as soon as the score fell. With a mixture you would miss the best choice. The third guess is made by a different mix of people than the second.

[The example and the limits of the stopping rule](codenames/results/single-peak.md)

</details>

## Chess ratings

### Can your question mark return without another game?

Lichess puts a question mark beside a rating when its uncertainty is too large. Imagine a new account playing once a day. Every opponent has your current rating and a rating deviation of 60. Play White first, then alternate colors. A rating deviation measures uncertainty in rating points. A new account starts at 500 points of uncertainty, and the question mark disappears below 110.

After game ten, the question mark disappears. You close the site. Could it return before tomorrow’s game, although you have neither won nor lost anything?

<details>
<summary>Hint</summary>

What does a game played yesterday tell us about a player today?

</details>

<details>
<summary>Answer</summary>

It returns roughly eight hours later. Across every possible sequence of ten wins, draws and losses under these assumptions, the crossing occurs between 7.94 and 8.13 hours after game ten.

The tenth result barely pushes uncertainty below the cutoff. Lichess lets uncertainty grow during inactivity, allowing for a player’s strength to change. The displayed rating itself stays put. You can lose the question mark at breakfast and get it back by dinner without losing a single point.

[The rating calculation and its assumptions](chess_ratings/results/calendar.md)

</details>

## Peggle

### What if the winner keeps getting the first shot?

Two equally skilled friends play repeated Peggle duels. Suppose starting gives either player a 70% chance of winning, and each duel otherwise starts fresh. The winner starts the next duel.

One friend wins all eight opening games. How surprising is that? For eight independent fair games, the chance that either friend sweeps is 2 out of 256, under 1%.

<details>
<summary>Hint</summary>

After the first win, who starts each remaining duel?

</details>

<details>
<summary>Answer</summary>

Whoever wins the first game needs seven more wins while starting. The chance of a sweep is 0.7⁷, about 8.24%. No particular winner had to be named in advance.

The result of one duel changes the conditions of the next. A streak can grow without any difference in skill. Toss a fair coin for the starter before each duel and the sweep chance drops back below 1%. This assumes the same starting advantage for both friends. The 70% is hypothetical.

[What six wins in ten duels tell you](peggle/README.md)

</details>
