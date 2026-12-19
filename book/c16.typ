#import "design.typ": *
#show: study
#set text(size:11pt)
#set par(leading:.44em,spacing:.75em)
#start(16,"Escape Velocity Nova","When neither winner wins")
In Escape Velocity Nova you fly a spaceship between star systems, land at planets and stations, and buy cargo to sell somewhere else. A reliable trading circuit can finance your next ship. But a trip takes more than the flight between stars.

A *jump* takes you to a neighboring star system. A *landing* takes you to a trading stop within a system. Two stations can share a system, so you can trade between them without jumping at all.

Consider two round trips. Port Kane to Altia and home earns 434 credits per ton, with one jump each way. Ver’ar Shan to Ver’ar Sho and home earns 334, with no jumps. Both require two landings per circuit.

Let $x$ be the cost of one landing, measured in jump-equivalent units. Assume fixed prices, enough cash to fill the hold, and no escort wages. Divide gross profit by travel cost. This isolates the route choice; financing a fleet will need another calculation.

#align(center)[#table(columns:(1fr,auto),[Circuit],[Profit per unit], [Port Kane–Altia],[434 ÷ (2 + 2#emph[x])], [Ver’ar local],[334 ÷ (2#emph[x])])]

#ask[When would you leave the local circuit for the larger profit? Find the landing cost at which these two routes tie. Then ask whether that tells us where to fly.]
#turn(title:"A tie with nobody in first place")
Equating the two rates gives
$ 434(2x)=334(2+2x), quad x=3.34. $
Both routes then earn exactly 50 credits per ton per unit of cost. That is a clean answer to our comparison. It is not yet an answer to the trading problem.

There is another circuit. Fly from Earth to New Ireland, three jumps away, and then back. The full round trip earns 742 credits per ton, using six jumps and two landings.

#align(center)[#text(size:15pt)[Earth $arrow.r.l$ New Ireland]
#caption[Three jumps each way. Two trading landings per completed circuit, counting the return to Earth.]]

At our carefully calculated tie, this route pays
$ 742/(6+2 times 3.34) approx 58.52. $
It beats both of the tied routes. Neither wins.

The starting map in version 1.1.1 contains many trading stops. Choosing the better of two plausible routes can overlook a third. An exact route calculation checks the whole modeled market, including circuits with more than two stops.

Before looking at that answer, there is one more trip worth trying. It earns more money than New Ireland with fewer jumps. Yet it will not always be better.
#turn(title:"Three markets, two star systems")
Leave Earth with Medical Supplies. Sell them at Port Kane for a gain of 337 credits per ton. Buy Equipment there and sell it on Europa for another 247. Bring Luxury Goods from Europa back to Earth for 225 more.

#align(center)[#table(columns:(1fr,auto,auto),[Leg],[Jumps],[Gain], [Earth → Port Kane],[2],[337], [Port Kane → Europa],[2],[247], [Europa → Earth],[0],[225], rule, [Whole circuit],[4],[809])]

Earth and Europa are both in Sol. Their leg needs no hyperspace jump, but you still have to land on Earth to sell. The circuit therefore takes four jumps and three landings.

#ask[Try both routes when a landing costs three jumps. What changes if we charge four?]

At three, the triangle pays 62.23 and New Ireland pays 61.83. At four, the triangle pays 50.56 and New Ireland pays 53. The longer flight avoids one landing.

This is why we kept jumps and landings separate. A map of distances alone would hide the reason to fly farther. And $x$ is a modeling choice, not a measured universal conversion between a landing and a jump.
#turn(title:"The tie that does matter")
The triangle and New Ireland trade places when
$ 809/(4+3x)=742/(6+2x). $
Cross-multiplying gives #emph[x] = 943/304, about 3.102. Both rates are then about 60.8.

At this tie we have a useful freedom. Both circuits return to Earth. Fly the triangle twice, New Ireland once, then choose again. Each circuit earns the same amount per unit of cost, so any mixture keeps that rate.

The calculation covers positive landing costs up to ten jumps. We haven’t settled larger costs.

#table(columns:(1fr,1fr),[Landing cost],[Best circuit], [Below 2.169],[Ver’ar local], [2.169 to 3.102],[Earth triangle], [3.102 to 10],[New Ireland])
#caption[Boundaries rounded here. Neighboring routes tie at the exact boundaries 167/77 and 943/304.]

How can a calculation rule out every longer itinerary? It assigns an accounting number to each port. Each leg's profit is bounded by the proposed best rate times its cost, plus the change in that number. Around a complete circuit those changes cancel. What remains bounds the whole trip.

A route attaining that bound is optimal under these assumptions. Our original tie at 3.34 is beyond the second switch. It marks no change in the best route at all.
#turn(title:"Then the market disappears")
*Story spoilers follow for the Wild Geese missions.*

Keep the landing cost at four and put your ship on Earth. New Ireland is the best destination in our model. Then you board a prison ship.

On the Wild Geese branch where Michaleen dies, “Free Eiric” sends you to board the prison ship in NGC-1894. That objective changes the system of Tuatha. New Ireland remains there, but its commodity exchange is gone.

Our winning circuit no longer exists as a trading route. The Earth–Port Kane–Europa triangle takes first place again, earning
$ 809/(4+3 times 4) approx 50.56. $
Before the rescue, New Ireland earned 53. This is a change in the available market, not in how we value landings.

The #link("https://github.com/arclabs561/games/blob/59bc93211194d2697f61c26ef0200ffdda59812c/tests/test_ev_nova.py#L531")[mission check] follows records 634 through 639. Boarding sets flag 850. Comparing maps immediately before and after, with other story flags clear and before recovery, changes only Tuatha.

This is a reconstruction from the game data, not a replayed save. It gives us a precise prediction to test in play. The route proof can be sound while its map ceases to describe the world outside the cockpit.
#turn(title:"The pilots had a payroll")
In a #link("https://mackys.livejournal.com/768899.html")[2009 trading diary], mackys rents six used heavy shuttles. The detail I would have forgotten is the last 2,000 credits. Spend those on freight and the escorts may leave halfway home.

#link("https://lparchive.org/Escape-Velocity-Nova/Update%2026/")[Decoy Badger] tries both of our Earth routes, then goes back to trading between Earth and Europa. No hyperspace delay means less money going to the fleet.

Those accounts do not measure a universal landing cost. They describe pilots with bills to pay. Our calculation assumes fixed prices, a full hold, enough money to buy cargo, and no escort wages.

Suppose the triangle incurs a total escort bill of $W$ credits each circuit, while the fleet carries $H$ tons. Its gross profit is $809H$, so the profit left per ton is
$ 809-W/H. $
To use that correction we need the actual fleet and the elapsed game days. More cargo space can bring both higher wages and slower jumps.

#ask[On your next flight, what would you record to decide whether an escort pays for itself? Would profit per trip, per game day, or per minute at the keyboard best describe what you want?]

The #link("https://github.com/arclabs561/games/tree/main/ev_nova")[route study and data notes] document the fixed-price model. The pilots remind us to decide what success means before optimizing it.
