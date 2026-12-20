#import "design.typ": *
#import "assets/arrow.typ": arrow as leg-arrow
#show: study
#set text(size:11pt)
#set par(leading:.44em,spacing:.75em)
#start(16,"Escape Velocity Nova","Which circuit pays best?")
In Escape Velocity Nova you fly a spaceship between star systems, land at planets and stations, and buy cargo to sell somewhere else. A reliable trading circuit can finance your next ship. But a trip takes more than the flight between stars.

A *jump* takes you to a neighboring star system. A *landing* takes you to a trading stop within a system. Two stations can share a system, so you can trade between them without jumping at all.

Consider two round trips. Port Kane to Altia and home earns 434 credits per ton, with one jump each way. Ver’ar Shan to Ver’ar Sho and home earns 334, with no jumps. Both require two landings per circuit.

Let $x$ be the cost of one landing, measured in jump-equivalent units. Assume fixed prices, enough cash to fill the hold, and no escort wages. Divide gross profit by travel cost. This isolates the route choice; financing a fleet will need another calculation.

#align(center)[#table(columns:(1fr,auto),[Circuit],[Profit per unit], [Port Kane–Altia],[434 ÷ (2 + 2#emph[x])], [Ver’ar local],[334 ÷ (2#emph[x])])]

#ask[When would you leave the local circuit for the larger profit? Find the landing cost at which these two routes tie. Then ask whether that tells us where to fly.]
#turn(title:"A tie with nobody in first place")
Equating the two rates gives
$ 434(2x)=334(2+2x), quad x=3.34. $
Both routes then earn exactly 50 credits per ton per unit of cost. Should we fly either one?

There is another circuit. Fly from Earth to New Ireland, three jumps away, and then back. The full round trip earns 742 credits per ton, using six jumps and two landings.

#align(center)[#text(size:15pt)[Earth $arrow.r.l$ New Ireland]
#caption[Three jumps each way. Two trading landings per completed circuit, counting the return to Earth.]]

At the same landing cost, this route pays
$ 742/(6+2 times 3.34) approx 58.52. $
That’s about 17% more than either of the first two routes.

What if we allow more than two stops?

The Earth–Port Kane–Europa circuit earns more than New Ireland and takes two fewer jumps. The catch is the extra landing.
#turn(title:"Three markets, two star systems")
Leave Earth with Medical Supplies. Sell them at Port Kane for a gain of 337 credits per ton. Buy Equipment there and sell it on Europa for another 247. Bring Luxury Goods from Europa back to Earth for 225 more.

#align(center, box(width: 250pt, height: 132pt, {
  let label(x, y, w, body) = place(top + left, dx: x, dy: y, box(width: w, align(center, body)))
  let leg(x, gain) = label(x, 33pt, 65pt, text(size: 10.5pt)[2 jumps \ *+#gain*])
  place(top + left, dy: 75pt, rect(width: 250pt, height: 56pt, fill: tint, radius: 4pt))
  label(80pt, 1pt, 90pt, [*Port Kane*])
  label(2pt, 86pt, 60pt, [*Earth*])
  label(188pt, 86pt, 60pt, [*Europa*])
  leg-arrow((33pt, 81pt), (99pt, 18pt), sea)
  leg-arrow((151pt, 18pt), (217pt, 81pt), sea)
  leg-arrow((191pt, 93pt), (57pt, 93pt), sea)
  leg(1pt, 337)
  leg(184pt, 247)
  label(72pt, 102pt, 106pt, text(size: 10.5pt)[0 jumps · *+225*])
}))
#caption[Start on Earth. Each arrow ends at a landing. Gains are in credits per ton. Both shaded stops are in Sol.]

The last leg needs no hyperspace jump, but you still have to land on Earth to sell. Altogether that’s 809 credits per ton in four jumps and three landings.

#ask[Try both routes when a landing costs three jumps. What changes if we charge four?]

At three, the triangle pays 62.23 and New Ireland pays 61.83. At four, the triangle pays 50.56 and New Ireland pays 53. The longer flight avoids one landing.

The value of $x$ depends on the pilot and ship. We haven’t measured it here.
#turn(title:"When to change routes")
The triangle and New Ireland trade places when
$ 809/(4+3x)=742/(6+2x). $
Cross-multiplying gives $x = 943/304$, about 3.102. Both rates are then exactly 60.8.

Both circuits return to Earth. Fly the triangle twice, New Ireland once, then choose again. At the tie any mixture keeps that rate.

We checked positive landing costs up to ten jumps.

#table(columns:(1fr,1fr),[Landing cost],[Best circuit], [Below 2.169],[Ver’ar local], [2.169 to 3.102],[Earth triangle], [3.102 to 10],[New Ireland])
#caption[Boundaries rounded here. Neighboring routes tie at the exact boundaries 167/77 and 943/304.]

Could a longer trip beat 60.8 at the tie? Multiply each leg’s cost by 60.8 and subtract that from its profit. On the triangle we get
$ +26.8, quad -63.2, quad +36.4. $
#assert(608 * 943 == 1886 * 304)
#assert.eq((3370 - 3102, 2470 - 3102, 2250 - 1886), (268, -632, 364))
Write 0 beside Earth, 26.8 beside Port Kane and $-36.4$ beside Europa. Each leg’s surplus equals the change in these numbers.

Give every port a number so that no leg earns more surplus than the change. Around any circuit the changes add to zero. That rules out every longer trip at once.
#turn(title:"Can you still trade there?")
*Story spoilers follow for the Wild Geese missions.*

At a landing cost of four, the route from Earth to New Ireland pays best on the starting map. A mission can close that market.

On the Wild Geese branch where Michaleen dies, “Free Eiric” sends you to board the prison ship in NGC-1894. That objective changes the system of Tuatha. New Ireland remains there, but its commodity exchange is gone.

Our winning circuit no longer exists as a trading route. The Earth–Port Kane–Europa triangle takes first place again, earning
$ 809/(4+3 times 4) approx 50.56. $
Before the rescue, New Ireland earned 53. This is a change in the available market, not in how we value landings.

The #link("https://github.com/arclabs561/games/blob/59bc93211194d2697f61c26ef0200ffdda59812c/tests/test_ev_nova.py#L531")[mission check] follows records 634 through 639. Boarding sets flag 850. Comparing maps immediately before and after, with other story flags clear and before recovery, changes only Tuatha.

We reconstructed the change from the game data. To check it in play, visit New Ireland in two saves, one just before boarding and one just after.
#turn(title:"Can you afford the escorts?")
In a #link("https://mackys.livejournal.com/768899.html")[2009 trading diary], mackys rents six used heavy shuttles and sets aside 2,000 credits for wages. Spend that money on freight and the escorts may leave halfway home.

#link("https://lparchive.org/Escape-Velocity-Nova/Update%2026/")[Decoy Badger] tries both of our Earth routes, then goes back to trading between Earth and Europa. No hyperspace delay means less money going to the fleet.

Until now we’ve assumed fixed prices, a full hold, enough cash to buy cargo and no wages. Let’s put wages back in.

Try a ten-ton load and keep the landing cost at four. Suppose the crew costs 100 credits on the triangle. After wages the triangle earns
$ (809 times 10 - 100)/16 = 499.375 $
credits per unit of travel cost. New Ireland takes 14 units and earns 7,420 credits before wages.

#ask[How much could you pay the crew on the New Ireland run before you’d do better on the triangle?]

At $7420 - 14 times 499.375 = 428.75$ credits, the routes tie. Pay 429 and the triangle wins. The load and wages are hypothetical. For your own fleet, record the days each circuit takes and what you pay per day.

#caption[#link("https://github.com/arclabs561/games/tree/main/ev_nova")[Prices, routes and data notes for version 1.1.1.]]
