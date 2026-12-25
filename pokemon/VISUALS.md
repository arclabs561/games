# Pokémon paper and field guide

The paper follows a choice from a type matchup to a whole battle. Give the reader a chance to make the choice before showing the result. A field guide page answers a narrower question at a glance. Can I recognize this trio, see who goes first and tell what to expect from each member?

## Visual references and their jobs

These are descriptions of the reference images and the decisions they informed. Keep private source images and scans outside the repository. The linked renderers are the reproducible examples.

| Reference | Keep | Apply it here |
| --- | --- | --- |
| Emerald Hall of Fame, three parties on mint bands with confetti | Full pixel silhouettes at the same apparent scale, generous space over heads, dark outlines on mint, one reading direction | [Ranked trios](trios.html) and the paper’s [illustrated podium](reader.py). Three members in battle order. Put the first name under the first sprite and mark the lead. Keep confetti away from data. |
| Emerald battle moves, lavender portrait column and colored type labels | Compact rows, move name beside a consistent type badge, no invented fourth slot | Tap a sprite in the guide. Preserve the Generation III damage category even for misleading names like Shadow Ball and Thunder Punch. |
| Blue party menu, six entries with HP strips | Name, number and gauge on one line of sight. A visible empty track even at zero. | [Dragonite replay](field_graphics.typ). Both bars start at the left and use the same maximum. Label the estimate separately from the actual result. |
| Glass Battle Tower against deep blue sky | Dark blue structure, pale light, warm focal accent | Navy running heads with a yellow rank tab. Keep sky imagery out of the text column. |
| Printed Japanese game covers and graphic tributes | One recognizable subject, bold silhouettes and a limited set of inks | Make the Pokémon or the comparison the focal point. Leave the paper quiet around it. Preserve clean plotting surfaces. |
| Six-spoke individual stats | Recognizable hexagon with direct labels and values | [Team inspector](trio_radar.typ) and [training comparison](radar_view.html). HP at noon. Clockwise from there, Attack, Defense, Speed, Special Defense, Special Attack. When the question concerns only two stats, show the pair on aligned tracks. |
| Games series, print and phone | New Computer Modern, one readable measure, mathematical notation and small numbered captions | [Paper](pokemon.typ) and [figure book](figure_book.typ). Keep calculations, proofs and caveats in the reading order. |

The guide uses navy `#123845`, emerald `#006757`, mint `#acf0ce`, yellow `#ffcf53` and warm paper `#fffdf3`. Reserve rust `#aa3c35` for contrasts. Use a different shape, line pattern or direct label as well as color. Keep image interpolation off for sprites. A dark screen changes the surrounding sheet, while the sprite and radar fields retain their light backgrounds. The web paper uses the serif stack in [reader.css](reader.css) with system controls. Do not typeset paragraphs in a pixel font.

## The two Emerald books

The page numbers below count PDF pages from the cover. The Prima scan has 242 pages. The US instruction booklet has 80. Both are visual references supplied by the reader. Keep the PDFs and their artwork outside the build. The radial diagrams are our own way of comparing teams. Prima uses horizontal bars for individual stats.

| Source and pages | What works | Where to use it |
| --- | --- | --- |
| Prima, *Pokémon Emerald Version*, 2005, PDF 15 (printed 12) | A wide type chart gives every symbol a key on its lower edge. Small worked examples sit below it. | Name the scale immediately beside the plot. Follow a count with the Pokémon or trainer lists that gave rise to it. |
| Prima, PDF 110–112 (printed 107–109) | The same two columns show different facilities. Violet headings, paired screens and team lists line up across the gutter. | Give each team the same space and axis order. Place both outcomes at the same height. Use violet `#352f60` for the opponent and pale lavender `#eae6f6` for the count. |
| Prima, PDF 119 (printed 116), Combusken and Blaziken | Portraits, stat strips and move tables recur in the same places for each evolution. Green stripes guide the eye across a row. | [Guide spreads](trio_guide.typ) keep positions fixed. Put the trio first, then the two questions. Keep each member’s moves and six exact stats together. |
| US booklet, *Pokémon Emerald Version*, PDF 26–27 | Thin red lines point from each label to one specific number on the battle screen. A short key explains the terms. | Put a value at the tip of its spoke. Explain which attempts count before the reader compares two shapes. |
| US booklet, PDF 29 and 44 | A dark name column anchors short lavender rows. One battle example shows what a held Berry did. | [Web comparison](trios.html#compare) places the counts and names under the diagrams. One sentence should say what changed for these two teams. |

### Choose the spokes to fit the question

- **Where did attempts end?** Read clockwise through battles 1–7, 8–14, 15–21, 22–28, 29–34 and Anabel alone at 35. Divide finishes by starts within each stretch. Five rings span 0–100%. The six fractions multiply to the share earning Silver. Keep the original cumulative counts available. Different teams can reach Anabel on different lists.
- **Who can take a hit?** Each of Silver Anabel’s five damaging types gets one spoke. One ring counts one teammate with a Generation III type multiplier below one, including zero. Show names beside the counts. The chart excludes abilities, item effects and remaining HP. It cannot recommend a safe switch on its own.
- Choose the dimensions before comparing the teams. Keep units, order and bounds fixed across each pair. Never rescale to a filtered maximum. Prefer an aligned table for precise differences and a line for time trends. Give the reader the underlying counts even when two outlines coincide.

## How to vary the pace

Explain what the computer copies before using family terms. In [the replacement test](review_gallery.html#S9) it takes one whole Pokémon from a second trio. In [the two-team trial](mating.html) it can take moves and training separately, then make an edit. In [the player trial](evolution.html) it copies settings from battle programs. Show a recorded example beside the aggregate. Keep the comparison team distinct from the teams that supplied the parts.

Open with a decision the reader can try. An early diagram should expose the simplest counterexample. When a threshold matters, draw the crossing and mark the tie. When an estimate failed, show the forecast beside the recorded outcome. Keep a proof uninterrupted when the algebra is already the shortest explanation. Read a contact sheet of the whole chapter and look for long sequences of nearly identical pages. Change the explanation before adding ornament.

Check Water/Ground on page one and the gold tie in the Ground sensitivity figure. In the Tower section compare the three leaders, survival counts, Metagross’s Attack and Latios’s Special Attack. Check Dragonite’s empty HP gauge and the three-team loop. Navigate by topic because page breaks change. Keep the paper title and section links functional in the bound book. Use the actual ranking data when placing sprites into the web edition. A table remains usable without the game artwork in the standalone paper.

## A single trio on a phone page

Show the team, its observed result and the exact tested set in that order. Mark the lead under its portrait. Pair the average streak with the share earning Silver, then state how many attempts and teams the ranking covers. Define a streak and the 35th-battle goal on the page.

An isolated survival radar makes the reader compare percentages with different denominators. On the guide card use three aligned bars for 14, 28 and 35 wins, all divided by the original starts. Print the counts and label both columns. The paired comparison view can retain its six conditional spokes because its table supplies the denominators.

A small resistance polygon conceals the identity of the Pokémon doing the work. On a single entry group Anabel's five attack types by the teammates who resist them. Name every teammate, including a visible “No teammate” when appropriate. Put the assumptions directly under the list. The individual stat values remain beside each member's moves, nature, ability and held item. A link supplies the full IV and EV record. Keep prospective move tips out of the primary result area unless a recorded battle supports the claim.

Keep one 352 × 700 pt phone page per trio. Use approximately 12 pt body text, explicit gaps between names and roles, and space around each member’s set. Two entries fit a landscape letter spread at 81% scale. Check the longest entry against the 672 pt content height. The guide should be legible with the page fitted to a phone screen.

## What must stay comparable

On the interactive plot, keep all finalists on the same axes when the list changes. Highlight the listed entries and show the inspected trio with a separate outline. A selector must reach overlapping dots. Show both ranks, the exact Silver count and the common number of attempts. Both outcomes come from the same streaks.

Compare the selected dot with the nearest mean streak in the full field. Use the unrounded totals, breaking ties by the original ranking order. A nearby mean does not imply similar streak lengths on any particular list. Count who won Silver on each shared list before explaining the gap. Keep survivor percentages conditional on entering a stage separate from the original-start counts.

In the practice gallery put the counts for the most frequent sequence of species beside rates per entry. Keep a common denominator down the sequence. A popular lead has more chances to finish first. The rate plot still mixes different teammates and players.

Practice tables put the entrant in the row. For shared opponents, each column changes the opposing program. A round robin changes the opponent team as well. Keep this distinction visible and show the actual opponent for the first replay. Keep generated practice scores out of the guide ranking.

- Rank the ordered, equipped trios tested on the same trainer lists. Sort before rounding, preserve ties, show the denominator and identify any filter. A victory in selection and a Tower streak answer different questions.
- Each radial scale starts at zero. Use five equal steps to 250 for the recorded level 50 stats, 31 for inherited values and 252 for training allocations. Label the chosen layer. Keep all six numbers and an accessible text equivalent. Area depends on axis order and has no team-strength interpretation.
- Keep [the notes](trio_notes.json) short and attach each to an actual move or ability. Describe a possibility and avoid claiming an action occurred without replay evidence. No fabricated move, portrait or perfect specimen.
- Display live values from the experiment records. A screenshot is visual review evidence only. The [ranking source](trio_guide.py) uses P80 and the saved species data. Pixel art comes from the configured local Emerald source checkout. Its license is separate from the code and has not been established here.

## Review before publishing

From the repository root run `just frontier-editions "$deps"` and open `dist/index.html` and `dist/trios.html`. For the registered gallery pass its existing archive folder as the second argument. Run `just book` and `just book-check` after changing the manuscript. Exercise [the guide tests](../tests/test_pokemon_trio_guide.py) with `POKEEMERALD_SOURCE="$deps/pokeemerald"`.

1. At 320 and 390 pixels, check both themes and a large desktop window. Read names, moves, axes and counts without zoom or horizontal scrolling. Test all three radar layers. The active member must remain identifiable.
2. Check the top ten, twenty, fifty and full list. Switch to Silver, then exclude the common pair. Make sure rank and denominator still refer to the stated field. Compare the early Dodrio entry with the later one.
3. Read the phone guide one entry at a time. Inspect paired print spreads. Verify the first, last and longest entries, no split rows and no missing move labels. Review the actual PDFs and the web page separately. Check Walrein and Swablu at reading size. Their tall source sheets need the first square framed at the top. Check that the two default teams cover Ghost with different members despite identical defense outlines.
4. When a new reference changes a decision, add a row with its identifying visual feature, what it should communicate and the corresponding renderer or test. Keep the earlier rationale visible if it still explains a tradeoff.
