#import "/tools/editions.typ": phone, visb, html-css
#context if target() == "html" { html.elem("style", html-css) }
#set document(title: "One word, two ways", date: none)
#let ink = rgb("#1a2538")
#let blue = rgb("#234f98")
#let rust = rgb("#ab411e")
#let hair = rgb("#b5c4d6")
#let tint = rgb("#e8eef8")
#let small(body, size: 10pt, color: blue) = text(
  font: "New Computer Modern", weight: "bold", size: size, fill: color,
  tracking: 0.045em, body)
#set page(..if phone { (width: 306pt, height: 534pt, margin: (x: 23pt, top: 29pt, bottom: 44pt)) }
  else { (paper: "us-letter", margin: (x: 1.57in, top: 0.98in, bottom: 0.98in)) },
  footer: context {
    let n = counter(page).get().first()
    if n > 1 {
      small(link(<contents>)[Contents], color: blue)
      h(1fr)
      small(str(n), color: ink)
    }
  })
#set text(font: "Libertinus Serif", fill: ink, size: if phone { 14pt } else { 12.6pt },
          hyphenate: false, lang: "en")
#set par(leading: 0.51em, spacing: 0.9em)
#set table(stroke: none, align: (left, right, right), inset: (x: 5pt, y: 4pt))
#show heading: set text(font: "Libertinus Serif", fill: ink, weight: 650, size: if phone { 23pt } else { 25pt })
#show heading: set par(leading: 0.32em)
#show heading: set block(above: 9pt, below: 14pt)
#let rule = table.hline(stroke: 0.6pt + hair)
#let titles = (
  ("Boggle", "Who gets the spare E?", <boggle>),
  ("Egyptian Ratscrew", "Can card 100 end the game?", <cards>),
  ("Pokémon", "One extra Ground attack", <ground>),
  ("Sorting books", "Where does black go?", <shelf>),
  ("Codenames", "Why change the guess?", <clue>),
  ("Mapping Pokémon", "Who is closest to Clauncher?", <maps>),
)
#let turn() = context if target() != "html" { pagebreak() }
#let start(i) = {
  let (game, title, dest) = titles.at(i)
  turn()
  small(upper(game))
  [#heading(level: 1, title)#dest]
}
#let next(i, title) = {
  if phone {
    turn()
    small(upper(titles.at(i).first()))
  } else { v(6pt) }
  heading(level: 2, outlined: false, text(size: if phone { 22pt } else { 18pt }, title))
}
#let diagram(alt, content) = figure(visb(content), alt: alt, numbering: none)
#let num(s) = s.split("/").map(float).fold(none, (a,b) => if a == none { b } else { a / b })
#let rounded(x, n: 2) = str(calc.round(x, digits: n))
#let pct(x) = rounded(x * 100) + "%"
#let die(c, live: true, side: 26pt) = box(width: side, height: side, radius: 4pt,
  fill: if live { blue } else { tint },
  align(center + horizon, text(weight: "bold", size: side * 0.64, fill: if live { white } else { blue }, c)))

#heading(outlined: false, text(size: if phone { 33pt } else { 38pt })[One word, #if phone { linebreak() }two ways]) <contents>
#text(size: 15pt, style: "italic")[What changes when you count it differently?]
#v(if phone { 9pt } else { 16pt })
#diagram("TEA and EAT use the same letters in a different order.", grid(columns: 7, column-gutter: 4pt, align: horizon,
  die("T"), die("E"), die("A"), box(width: 22pt, align(center)[→]), die("E", live: false),
  die("A", live: false), die("T", live: false)))
#v(if phone { 12pt } else { 22pt })
#for (i, row) in titles.enumerate() {
  let (game, title, dest) = row
  block(width: 100%, above: 0pt, below: 0pt, stroke: (top: hair + 0.55pt),
        inset: (y: if phone { 10pt } else { 15pt }))[
    #set par(leading: 0.36em)
    #link(dest)[#small(upper(game), size: 9pt) #h(1fr) #context if target() != "html" {
      small(str(counter(page).at(dest).first()), color: rust)
    }\
    #text(size: if phone { 14pt } else { 17pt }, title)]
  ]
}

#start(0)
Shuffle T, E, E and A into these four squares. Trace a word by moving to a neighbor, even diagonally. You can’t use a square twice. Which word turns up more often, TEA or EAT?

#let fork(a, b, c, d, spare: false) = grid(columns: 3, gutter: 3pt, die(a), [], die(b),
  [], die(c), [], die(d, live: not spare), [], [])
#diagram("At left T and A flank the center E. At right either top E can reach A, then T.",
  grid(columns: 2, column-gutter: 30pt, row-gutter: 8pt, align: center,
    fork("T","A","E","E",spare: true), fork("E","E","A","T"),
    [One TEA], [Two ways to EAT]))
The corners can’t reach one another. Every word goes through the center on its second letter.

An E lands there half the time. You get one TEA. An A lands there a quarter of the time. You can start EAT at either E. With T in the center, neither word works.

Each word averages half a path per shuffle. But you only score a word once. *TEA scores twice as often.*

#next(0, "On all sixteen dice")
#let words = json("/boggle/results/word-probabilities.json").anagrams
Pick any three-square path on the full board. If it reads TEA, move the first die to the end and slide the others along. Now it reads EAT. The reverse move undoes it. Both rolls are equally likely.

The average path counts still match. Here’s the exact count for the New Boggle dice, including ATE.

#figure(table(columns: 3, table.header([Word], [Paths per roll], [Rolls with word]), rule,
  ..("tea", "ate", "eat").map(k => {
    let w = words.at(k)
    (strong(upper(k)), w.expected_paths, pct(num(w.probability)))
  }).flatten(), rule))
When EAT appears, how many paths does it have? Divide its paths per roll by its chance of appearing. That gives *#rounded(num(words.eat.expected_paths) / num(words.eat.probability))* paths, against *#rounded(num(words.tea.expected_paths) / num(words.tea.probability))* for TEA.

A second path might help you spot EAT. Once you’ve written it down, the second path earns you nothing.

#start(1)
#let R = json("/egyptian_ratscrew/paper.json")
Shuffle these six cards and deal them alternately to two players. Whoever gets the first card leads.
#diagram("Two twos, two threes, a jack and a queen.", grid(columns: 6, gutter: 4pt,
  ..R.deck.map(c => box(width: 34pt, height: 46pt, radius: 3pt, stroke: hair + 0.8pt,
    align(center+horizon, text(size: 20pt, weight: "bold", fill: if type(c) == str { rust } else { ink }, str(c)))))))
Take turns laying a card. A jack gives the other player one try to reply with a royal, a queen gives two. A royal reverses the challenge. If the reply fails, the challenger wins the pile.

On a pair or a sandwich like 2–3–2, toss a fair coin for the pile first. Even an empty hand can win. Put the pile under the winner’s hand, oldest card first. The winner leads. Stop when only one hand has cards and no challenge remains.

After card 19, half the surviving games end within six cards. *What odds would you give the very next card?*

#next(1, "Six chances to finish")
Split the chance of lasting past card 19 into 38 equal parts. Here’s how many remain after each card.
#let mass = (38,)
#for q in R.hazards { mass.push(calc.round(mass.last() * (1 - num(q)))) }
#assert.eq(mass, (38, 30, 30, 30, 24, 21, 19))
#diagram("Remaining weights after cards 19 through 25 are 38, 30, 30, 30, 24, 21 and 19.",
  grid(columns: (auto, 152pt, auto), column-gutter: 9pt, row-gutter: 5pt, align: (right+horizon,left+horizon,right+horizon),
    small[Card], [], small[Left],
    ..mass.enumerate().map(((i,n)) => (
      text(size: 11pt, str(i+19)),
      box(width: n * 4pt, height: 9pt, fill: if i in (2,3) { rust } else { blue }),
      text(size: 11pt, weight: "bold", str(n)),
    )).flatten()))
Card 20 ends the game with probability 8/38, about 21%. Cards 21 and 22 can’t end it. Of the 30 parts left, 6 disappear on card 23. That’s one in five.

Why does this repeat? Counting all deals and slap outcomes shows that after card 25, *each* of the #R.live_positions_at_19 surviving positions has exactly half its weight at 19. Play from that same mix and the pattern repeats.

Add thirteen cycles to cards 22 and 23. Card 100 is safe. Card 101 ends one game in five that reach it.

#start(2)
#let P = json("/pokemon/results/ground-defense.json")
Give every Pokémon the same defenses. Let one attack of each of the 18 types hit it. Each hit would deal one point before type effects. Ignore abilities and items. Which typing takes the least damage?

#figure(table(columns: 3, table.header([Typing], [Total], [Ground alone]), rule,
  [Steel/Fairy], [#num(P.steel_fairy.first())], [×#P.steel_fairy.last()],
  [Steel/Flying], [#num(P.steel_flying.first())], [×#P.steel_flying.last()], rule))

These two beat all the other typings that occur in Generation VII. The next best takes #num(P.other_typings_minimum_intercept) points.

Steel/Fairy wins by a quarter of a point per round. But Ground hits it for double damage and can’t touch Steel/Flying.

*How often would you need an extra Ground attack to wipe out the lead?*

#next(2, "A tie on hit 145")
Run eight rounds of the eighteen attacks. Steel/Fairy saves a quarter of a point each round, enough to pay for one extra Ground hit.
#let total(t) = int(8 * num(t.first()))
#diagram("Eight rounds cost Steel/Fairy 106 and Steel/Flying 108. One more Ground hit ties them at 108.",
  grid(columns: 4, column-gutter: 11pt, row-gutter: 9pt, align: (left,right,center,right),
    [], small[8 rounds], [], small[Total],
    [Steel/Fairy], [#total(P.steel_fairy)], text(fill: rust)[+2 →], strong[108],
    [Steel/Flying], [#total(P.steel_flying)], [+0 →], strong[108]))
With two extra Ground hits, Steel/Flying wins. Could a third typing overtake it?

Every other typing starts at #int(8 * num(P.other_typings_minimum_intercept)) or more. An extra hit can only add damage. Steel/Flying stays at 108 however many more you throw at it.

That settles all #P.typings typings for this test. To pick a team, you’d still want to know which attacks your opponents actually use.

#start(3)
#let S = json("/maps/results/shelf-distance.json")
Arrange black, midnight blue and dark slate gray books to minimize the sum of the two color changes. *Which book goes in the middle?*

Here are the distances on two color scales. Try each column separately.
#let distances = S.three_books.distances
#figure(table(columns: 3, inset: (x: 3pt, y: 3pt),
  table.header([Pair], [Oklab], [CIEDE2000]), rule,
  ..((0,1,"Black, blue"),(0,2,"Black, gray"),(1,2,"Blue, gray")).map(((a, b, label)) =>
    (label, rounded(distances.Oklab.at(a).at(b), n: 3),
     rounded(distances.CIEDE2000.at(a).at(b), n: 2))).flatten(), rule))

Only two of the three pairs touch. To leave out the largest distance, put that pair at the ends.

#let spine(c) = box(width: 24pt, height: 58pt, radius: 1.7pt,
  fill: ("black": black, "midnightblue": rgb("#191970"), "darkslategray": rgb("#2f4f4f")).at(c),
  align(center + horizon, text(fill: white, weight: "bold", size: 12pt, upper(c.first()))))
#let shelf(metric) = grid(columns: 3, column-gutter: 1pt, ..S.three_books.best.at(metric).map(spine))
#diagram("Oklab puts midnight blue between black and gray. CIEDE2000 puts gray in the middle.",
  grid(columns: 2, column-gutter: 34pt, row-gutter: 8pt, align: center,
    shelf("Oklab"), shelf("CIEDE2000"), [Oklab], [CIEDE2000]))
Oklab puts blue in the middle. On the other scale, black and blue are just far enough apart to put gray between them.

#next(3, "One bad neighbor")
Now use all #S.colors distinct named CSS colors and stick to Oklab. Would the row with the smallest total change also have the smallest worst jump?

#let best = S.orders.shortest.Oklab
#let som = S.orders.at("1D SOM").Oklab
#figure(table(columns: 3, table.header([Shelf order], [Total], [Worst]), rule,
  [Shortest route], strong(rounded(best.total, n: 3)), rounded(best.largest, n: 3),
  [Self-organizing map], rounded(som.total, n: 3), strong(rounded(som.largest, n: 3)), rule))

The second shelf comes from a self-organizing map, a line of points trained to follow the colors. Its worst jump is the smallest possible. *Can you prove that by looking at one book?*

Black needs a neighbor even if you put it at an end. Its unique closest neighbor is midnight blue, #rounded(S.three_books.distances.Oklab.first().at(1), n: 3) away. The second row never jumps farther than that.

*Black must go at an end* in every order that achieves this bound. Give it two neighbors and one has to be worse.

#start(4)
Give the clue *BORDER* to a computer playing Codenames. On the first 25 words in our deck, it picks AREA. Move its entire word map without changing a single distance and it picks AGENT.

The computer picks the word making the smallest angle with the clue, seen from the origin. Move your eye instead of the map. Here’s a sketch.
#let sight(y) = box(width: 118pt, height: 80pt, {
  for (i,w) in ("AGENT", "BORDER", "AREA").enumerate() {
    let end = 10pt + 30pt * i
    place(top+left, line(start: (8pt,y), end: (60pt,end), stroke: if i == 1 { 1.4pt + rust } else if (i == 2) == (y == 10pt) { 1.4pt + blue } else { 0.8pt + hair }))
    place(top+left, dx: 65pt, dy: end - 4pt, text(size: 10.5pt, fill: if i == 1 { rust } else { ink }, w))
  }
  place(top+left, dx: 5pt, dy: y - 3pt, circle(radius: 3pt, fill: ink))
})
#diagram("From the high dot AREA makes the smaller angle with BORDER. From the low dot AGENT does.",
  grid(columns: 2, align: center, column-gutter: 14pt, row-gutter: 5pt,
       sight(10pt), sight(70pt), [AREA wins], [AGENT wins]))
The three words stay put. From the upper dot the lower gap looks narrower. From the lower dot it’s the upper gap.

Why move? A common step before principal component analysis is to center the data. Here that puts the origin at the average position of all 400 words.

#next(4, "How often does it matter?")
A larger cosine means a smaller angle with BORDER.
#figure(table(columns: 3, table.header([Viewpoint], [AREA], [AGENT]), rule,
  [Original origin], strong[0.136], [0.131],
  [Mean of the deck], [0.103], strong[0.126], rule))
Moving the origin changes *7.03%* of first picks. We count all 400 clues and all boards of 25 other words equally, even if nobody would play them.

How often do both lists pick AREA for BORDER? Include AREA. Of the 398 other candidates, exclude the $m$ words that beat AREA in either list. Choose 24 of the remaining $398 - m$. Sum over possible winners to count each agreement once.

*Can two different lists always agree?* Shuffle the last 24 words. Every board has at least one better word. Now swap places 375 and 376 in the original list. Exactly one board changes its answer. It holds the bottom 25 words.

#start(5)
Clauncher is a Water type. Which is closer to it in base stats, Squirtle or Chikorita? Squirtle is also Water. Chikorita is Grass.

#figure(table(columns: (auto, auto, auto, auto, auto, auto, auto),
  align: (left, right, right, right, right, right, right), inset: (x: 3pt, y: 4pt),
  table.header([], [HP], [A], [D], [SA], [SD], [S]), rule,
  [Clauncher], [50], [53], [62], [58], [63], [44],
  [Squirtle], [44], [48], [65], [50], [64], [43],
  [Chikorita], [45], [49], [65], [49], [65], [45], rule))
#text(size: 11pt, style: "italic")[Hit points, attack, defense, special attack, special defense and speed.]

Square the six differences and add them up. For Squirtle that gives
$ 36 + 25 + 9 + 64 + 1 + 1 = 136. $
For Chikorita,
$ 25 + 16 + 9 + 81 + 4 + 1 = 136. $
Among 705 distinct sets of stats in the first six generations, no other set is this close.

*Which neighbor should a map put closest if it preserves these stat differences?*

#next(5, "How good is a perfect copy?")
*Either.* Flip a coin to pick Squirtle or Chikorita. Now copy all six stats exactly and flip again. How often do the names agree?

*Half the time.* The notebook’s precision score breaks ties independently. Ask instead whether each pick is a nearest neighbor and both copies score *100%*.

#let neighbors = (
  ("Swirlix", -1.670, -0.079, 247),
  ("Skrelp", -0.019, -2.016, 262),
  ("Chikorita", 0.392, 2.597, 136),
  ("Exeggcute", -2.462, 1.154, 937),
  ("Squirtle", -0.393, 2.938, 136),
)
#let detail = box(width: 102pt,height: 125pt,{
  let point(id, x, y, shade) = {
    place(top+left, dx: 62pt + 21pt*x, dy: 63pt - 21pt*y,
      circle(radius: 7.5pt, fill: shade, inset: 0pt,
        align(center+horizon,text(size: 10.5pt, weight: "bold",fill:white,id))))
  }
  point("C",0,0,ink)
  for (i, row) in neighbors.enumerate() {
    point(str(i+1), row.at(1), row.at(2), if row.last()==136 {blue} else {rust})
  }
})
#diagram("The five closest points to Clauncher in the saved t-SNE map. The two closest in stats rank third and fifth.",
  grid(columns: (auto, auto), column-gutter: 4pt,align: center+horizon,detail,{
    set text(size: 11.5pt)
    table(columns: (auto,auto,auto), align: (right,left,right), inset:(x:3pt,y:3pt),
      table.header([Map], [Name], [Stats]), rule,
      ..neighbors.enumerate().map(((i, row)) => {
        let shade = if row.last()==136 { blue } else { rust }
        (text(fill:shade, weight:"bold",str(i+1)), row.first(), str(row.last()))
      }).flatten(),rule)
  }))
#text(size: 11pt,style:"italic")[The five nearest dots to Clauncher (C) on the t-SNE map, in order. The last column gives the sum of squared stat differences. Smaller is closer.]

The map puts Swirlix first. Neither rule gives it credit. The two right answers come third and fifth. On the self-organizing map, Swirlix shares Clauncher’s square. Both right answers sit one square away.
