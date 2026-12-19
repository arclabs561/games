#import "design.typ": *
#show: study
#set text(size:11pt)
#set par(leading:.45em, spacing:.8em)
#start(11, "Chess ratings", "Why the question mark?")

You and a friend each win a blitz game on Lichess. You both started at 1500 and gained 30 points. One screen shows *1530?* and the other *1530*. How can the site be more certain about one of you?

Blitz is chess on a short clock. The site uses the rating to estimate your playing strength. A second number, the *rating deviation*, measures uncertainty about that estimate. A deviation of at least 110 earns the question mark. That mark can even come back while you’re asleep.

Suppose both winners played White against opponents rated 1500. White moves first, and the system allows White a small advantage. Everything so far looks the same. But how well does it know the opponents?

#ask[Before looking below, decide which result should teach the system more. A win against a well-established 1500, or a win against someone whose 1500 is still uncertain?]

The second opponent might be much weaker or stronger than the number suggests. A result against that opponent gives a less definite reference point. The winner's rating change alone cannot recover the missing information.

#turn(title: "What the 30 points conceal")

Work the update backward from an *exact* 30-point blitz gain. The inferred deviation depends on the opponent and the winner’s color.

#table(columns:(1.4fr,1fr,1fr),
[Opponent's deviation],[Win as White],[Win as Black],
rule,
[60],[104.5],[101.1],
[200],[112.5],[109.3],
rule)
#caption[Winner's deviation after the game. Only 112.5 is at or above the provisional cutoff of 110. Displayed integer gains are rounded, so these are exact-gain examples.]

Against the two opponents, White’s deviation starts at about 109.4 and 116.9 respectively. Neither player crosses 110 during the win. Change both winners to Black and both finish below 110.

Can the mark come back without a game? Play one draw a day against an equally rated opponent with deviation 60, starting from a new account and alternating colors from White. After the tenth draw, the deviation is about 109.9197. While you wait, the system adds uncertainty. After $h$ hours it is approximately

$ sqrt(109.9197^2 + 2.1742h). $

Set this equal to 110. The mark returns about 8.13 hours later without a game or a rating change. The cutoff does not certify that the rating has reached your true strength.

#caption[Source. The chess ratings study’s Glicko-2 port and calendar calculation, based on Lichess lila and scalachess. All 59,049 ten-game result records give return times of 7.94–8.13 hours under these assumptions.]
