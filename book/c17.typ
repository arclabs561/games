#import "design.typ": *
#show: study
#set text(size: 11.4pt)
#set par(leading: .44em, spacing: .8em)
#start(17, "Pokémon", "A weakness for everything")

Pokémon are creatures that battle using moves. Each move has a type, such as Fire or Water. Each creature has one or two types of its own.

The type chart changes how much a hit hurts. Water against Fire does double damage. Fire against Water does half. A double-damage hit is called *super-effective*.

Could a few attack types cover every defender’s weakness? This is a chart puzzle: we have not assigned legal moves to a team. Start with single types. These seven make a useful test.

#table(columns:(1fr,1.65fr), inset:(x:3pt,y:3pt),
  [Defender], [Its weaknesses], rule,
  [Normal], [Fighting],
  [Electric], [Ground],
  [Water], [Electric, Grass],
  [Psychic], [Bug, Ghost, Dark],
  [Bug], [Fire, Flying, Rock],
  [Dragon], [Ice, Dragon, Fairy],
  [Fairy], [Poison, Steel], rule)

No attack appears in two rows. Each row needs its own answer, so *at least seven* attack types are needed.

Fighting, Ground, Electric, Dark, Flying, Ice and Poison work against all 18 single types. Here’s how to check the other eleven.

#text(size:10.7pt)[Fighting hits Ice, Rock, Dark and Steel. Ground hits Fire and Poison. Electric hits Flying. Dark hits Ghost. Flying hits Grass and Fighting. Ice hits Ground.]

#turn(title: "Two types change the answer")

Against a two-type creature, multiply the two chart entries. Ice hits Ground for double damage, but Water halves it again. Against Water/Ground, that makes $2 times 0.5 = 1$. Electric does nothing to Ground. None of our seven attacks hits this pair super-effectively.

Let’s include all 171 possible typings, the 18 singles and 153 pairs. The same proof now has ten rows.

#table(columns:(1.15fr,1.35fr), inset:(x:3pt,y:2.5pt),
 [Defender], [Its weaknesses], rule,
 [Normal], [Fighting],
 [Electric], [Ground],
 [Normal/Ghost], [Dark],
 [Water/Ground], [Grass],
 [Bug/Steel], [Fire],
 [Ghost/Dark], [Fairy],
 [Ghost/Fairy], [Ghost, Steel],
 [Ground/Flying], [Ice, Water],
 [Water/Flying], [Electric, Rock],
 [Water/Grass], [Bug, Flying, Poison], rule)

Again, no shared weakness. We need at least ten attacks. The first six are forced. Choosing one from each remaining row leaves $2 times 2 times 2 times 3 = 24$ possibilities.

Checking the whole chart leaves *nine that work*. One adds Ghost, Water, Rock and Poison to the forced six. So ten is enough, too.

#caption[This uses the Generation 6 chart and every theoretical typing. Abilities and other battle rules are left out. A weakness here means a multiplier above 1, including quadruple damage.]

#turn(title: "Now take the hits")

We’ve been choosing attacks. What if you wanted a creature that took as little damage as possible?

Give each attack the same starting damage, one point. Let one hit of each of the 18 types land, and add the damage after type effects. A neutral hit adds one point, a resisted hit adds less, and an immunity adds nothing.

For this second puzzle, use the 146 typings that actually occur among Generation 7 Pokémon. Keep the same chart and leave abilities out.

#table(columns:(1.3fr,.8fr,.8fr),
 [Typing], [18 hits], [Ground hit], rule,
 [Steel/Fairy], [13.25], [2],
 [Steel/Flying], [13.50], [0], rule)

These are the best two. Every other typing takes at least 14.25 points. Steel/Fairy wins our test, but only by a quarter of a point.

Now let one extra Ground attack land. Steel/Fairy takes two more points. Steel/Flying takes none, because Flying is immune to Ground. The winner changes.

#ask[*How rarely could that extra Ground hit arrive and still wipe out Steel/Fairy’s lead?*]

#turn(title: "One hit in eight rounds")

After eight rounds of the 18 attacks, Steel/Fairy has saved eight quarters of a point. That is just enough to pay for one extra Ground hit.

#table(columns:(1.25fr,.8fr,.8fr,.7fr),
 [Typing], [8 rounds], [Extra hit], [Total], rule,
 [Steel/Fairy], [106], [+2], [108],
 [Steel/Flying], [108], [+0], [108], rule)

They tie on hit 145. Add another Ground hit and Steel/Flying wins.

Could a third typing slip past them? Every other candidate starts at 114 points or more after eight rounds. More attacks cannot subtract damage. Steel/Flying stays at 108, however many extra Ground hits we add. Nobody else can catch it.

We can say exactly where the winner changes. If $x$ is the number of extra Ground hits per round, the totals are

$ 13.25 + 2x quad "and" quad 13.50. $

They meet at $x = 0.125$. Below that, Steel/Fairy wins. Above it, Steel/Flying wins.

The chart stayed fixed; our attack mix changed. In battle, an opponent chooses moves. Smogon’s #link("https://www.smogon.com/smog/issue40/identifying-threats")[threatlist guide] warns that a Fighting-type carrying Knock Off can punish a Psychic or Ghost answer. Abilities matter too: Levitate can make an otherwise vulnerable target immune to Ground attacks. Before choosing a defender, check its actual opponent’s moves and its own ability. Our sums answer a narrower question.
