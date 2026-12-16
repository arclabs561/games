# Five puzzles to try

Everything you need is on the page. Try each puzzle before looking at the hint.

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

This is Hall’s marriage theorem in miniature. You can give each letter its own die exactly when every group of letters has enough dice between them. Count a repeated letter twice. Once you have the dice, lay them in a snake across the board.

The classic dice can spell CUPCAKE. Read the bold faces on these seven different dice.

AA**C**IOT · GILR**U**W · EHIN**P**S · A**C**DEMP · **A**BILTY · D**K**NOTU · **E**EFHIY

[The cube test and the two editions](boggle/README.md#can-cup-and-cake-share-their-dice)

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

Checking all 55 transcribed cards shows that this change repairs twelve pairs. Seven had matched twice and five had lost a match. Zoom in on the scan and you can see the carrot nose.

[How many mistakes can the cards correct?](spot_it/results/observed.md#how-many-errors-can-the-deck-correct)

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

The two groups of three are the same size. Only one has a guess that splits it three ways.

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

Find a home for the black two, buy one more turn in Hanabi or put a price on a landing in EV Nova.

## Drive Ya Nuts

### Can you fill this corner?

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

Put A in the middle. Pick two different pieces for the spaces on its left. Can you match all three touching edges?

![Two empty hexagons face the 3 and 4 on A. The two edges marked with question marks must match.](drive_ya_nuts/figures/corner.svg)

<details>
<summary>Hint</summary>

Read around the upper piece to the number just before 3. On the lower piece, look just after 4.

</details>

<details>
<summary>Answer</summary>

Try B above and C below. Their common edge reads 2 on one side and 5 on the other. Changing pieces won’t help. On every piece from B to G the number before 3 is even, and the number after 4 is odd. On B, wrap around from 4 to 1.

So A cannot sit in the middle. Yet the set has twenty solutions up to rotation. Each other piece works in the middle at least three times.

[The twenty arrangements and a second forbidden corner](drive_ya_nuts/README.md#twenty-solutions-yet-one-nut-cannot-be-the-center)

</details>

## FreeCell

### Should the 3♦ go home?

In this version of FreeCell you have one empty cell for a spare card. Move the bottom card of a column onto the next higher card of the opposite color, into an empty column, or into the free cell. You may also send cards home by suit, starting with the ace. They can’t come back.

In deal 5319 the diamonds are home through the 2, hearts through the 4 and spades through the 3. No clubs are home.

```text
 J♣  J♥  5♣  4♦  4♣  J♦  Q♠  A♣
 6♠  8♣  K♥ 10♣ 10♥  8♦  7♠  Q♥
 6♥  9♣  8♠  9♠  4♠  8♥  7♣  9♥
 5♦ 10♦  7♥  J♠  6♦  3♦  K♠  K♦
 5♥  9♦  Q♦  2♣  3♣   ·  K♣  7♦
 Q♣  6♣   ·   ·   ·   · 10♠   ·
  ·  5♠   ·   ·   ·   ·   ·   ·
```

The 3♦ can go home. Before you send it, can you free the J♠ and move it onto the Q♦ in two moves, leaving the cell empty throughout?

<details>
<summary>Hint</summary>

The 2♣ covers the jack. Where can a black two go?

</details>

<details>
<summary>Answer</summary>

Put the 2♣ on the 3♦. Move the J♠ onto the Q♦. The free cell is still available and the deal can still be won.

Sending the 3♦ home first loses the whole game. That takes more work to prove. An exhaustive search reaches twenty positions from there. In all twenty the A♣ stays buried at the top right, so no club can ever go home. [Keller’s FAQ](https://www.solitairelaboratory.com/fcfaq.html) records the deal.

[The deal and its checked continuations](freecell/README.md#can-sending-a-card-home-lose-the-game)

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

### Can a clue buy you a turn?

You and a partner are playing Hanabi. You can see each other’s cards but not your own. Only two cards still score a point, the white five and the blue five. Both are ready to play. Your partner holds the white five. The blue five is either in your hand or the last card in the deck.

You alternate turns. Playing or discarding a card means drawing a replacement if there is one. Once someone draws the last card, you each get one more turn, starting with the other player.

You can spend a turn pointing out **all the fives** in your partner’s hand. There are no other fives left. No draw follows a clue. You have enough clues left. It’s your turn. How can you be sure of scoring both points?

<details>
<summary>Hint</summary>

Tell your partner where their five is. What can they see that you can’t?

</details>

<details>
<summary>Answer</summary>

Point out the white five. Your partner can now decide who should draw the last card.

![If your partner sees the blue five, they point it out. You play it and draw the last card, then they play white. Otherwise they play white and draw blue. You point it out and they play it.](hanabi/figures/last-draw.svg)

In the recorded game, a discard drew the last card too soon. After your partner played the white five, any of your five cards could be the blue five. The one person who could see it had no turn left to tell you.

[The two possible hands and the last guess](hanabi/results/forced-choice.md)

</details>

## Tenzi

### How fast do you have to switch?

Roll ten dice until they all match. You’ve set aside four sixes when five of the other dice come up twos. Do you switch?

With fair six-sided dice, sticking with the most common number from your first roll averages 15.348 rolls per game. Switch whenever another number has more matches and the average falls to 15.294.

Suppose a roll usually takes one second. How much extra time per game can you spend looking for switches before the saving disappears?

<details>
<summary>Hint</summary>

Compare the time for a whole game first. The two averages already include games in which you never switch.

</details>

<details>
<summary>Answer</summary>

About **54 milliseconds per game**. That’s 15.348 seconds minus 15.294. Spread over the rolls, the allowance is about 3½ milliseconds each.

A 1% slowdown brings the switching time to about 15.45 seconds. Sticking with the first number now wins on average time. Nobody timed the players here.

[When keeping two pairs can help](tenzi/README.md#when-two-faces-help)

</details>

## Yahtzee

### Keep the six or keep four ones?

You have 230 points in Yahtzee and one reroll left. Only Chance is open. You’ll add the sum of all five dice. You already scored 50 for a Yahtzee, so five of a kind earns another 100 points.

You roll **1 1 1 1 6**. Keep the six and reroll the other four dice, or keep the ones and reroll just the six? Which choice gives a higher average score? Which would you take if you knew you needed 300 to win?

<details>
<summary>Hint</summary>

A fair die averages 3½. Each keep gives you a shot at another Yahtzee, but the odds differ.

</details>

<details>
<summary>Answer</summary>

Keep the ones for both. You average 4 + 3½ on the dice, plus a one-in-six chance of 100 extra points. That gives **254.17** in all. Keeping the six gives 6 + 4 × 3½ on average, but you need four more sixes for the bonus. Your average is **250.08**. Only the bonus can get you to 300.

Now suppose you can’t see your opponents’ scores. Each plays independently to maximize their average score. Using the exact score distribution for that strategy, against one opponent, keeping the six wins outright 51.50% of the time, compared with 47.57% for the ones. A miss with the ones leaves you on 236 to 240.

Against nine opponents a modest score rarely beats everyone. The ones win 7.97% of the time. The six wins just 0.33%.

[The calculation for one, three and nine opponents](yahtzee/README.md#does-a-larger-field-change-the-move)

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

### Would you ask for a third guess?

In this small game of Codenames, one clue points to three team words. The fourth word is the assassin. A team word earns one point. The assassin costs three points and ends the turn.

You decide how many guesses to allow before you know who will play.

- One partner will find a team word and then pick the assassin.
- The other will find all three team words.

You get the first partner one time in three. Two guesses score worse on average than one. Is there any reason to try three?

<details>
<summary>Hint</summary>

Who is still guessing when the third pick arrives?

</details>

<details>
<summary>Answer</summary>

The first partner scores 1, −2 or −2 as you raise the limit. The second scores 1, 2 or 3. Count the second partner twice.

| Maximum guesses | Average score |
|---|---:|
| One | 1 |
| Two | (−2 + 2 + 2) / 3 = ⅔ |
| Three | (−2 + 3 + 3) / 3 = 1⅓ |

Only the second partner ever gets a third guess. You collect the extra point two times in three and take no extra risk.

The same dip and recovery can occur when both partners have some chance of picking every word.

[When it’s safe to stop testing higher counts](codenames/results/single-peak.md)

</details>

## Chess ratings

### How long can a rating stay settled?

Lichess gives a new rating a question mark. It disappears when the rating deviation, a measure of uncertainty, drops below 110. The deviation can grow again between games.

You’ve played one game a day and drawn all ten. At 9 a.m. the tenth game ends and the question mark disappears. Your squared deviation is now about 12,082.33. While you’re away it rises by about 2.174 per hour. When should you expect the question mark back?

<details>
<summary>Hint</summary>

How much farther does 12,082.33 have to climb to reach the square of 110?

</details>

<details>
<summary>Answer</summary>

About **5:08 p.m.** The threshold is 110 × 110 = 12,100. The gap of 17.67 takes just over eight hours to close. Your rating hasn’t moved a point.

How much did the ten draws matter? Start a new account, alternate colors from White and always face an opponent at the same rating with deviation 60. In all 59,049 possible ten-game records the mark vanishes after game ten and returns 7.94 to 8.13 hours later.

[How Lichess updates uncertainty between games](chess_ratings/results/calendar.md#what-grows-while-you-are-away)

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
