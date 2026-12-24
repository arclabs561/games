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
| Six-spoke guidebook stat diagram | Recognizable hexagon with direct labels and values | [Shared radar](trio_radar.typ) in the paper, team guide and web inspector. HP at noon. Clockwise from there, Attack, Defense, Speed, Special Defense, Special Attack. |
| Games series, print and phone | New Computer Modern, one readable measure, mathematical notation and small numbered captions | [Paper](pokemon.typ) and [figure book](figure_book.typ). Keep calculations, proofs and caveats in the reading order. |

The guide uses navy `#123845`, emerald `#006757`, mint `#acf0ce`, yellow `#ffcf53` and warm paper `#fffdf3`. Reserve rust `#aa3c35` for contrasts. Use a different shape, line pattern or direct label as well as color. Keep image interpolation off for sprites. A dark screen changes the surrounding sheet, while the sprite and radar fields retain their light backgrounds. The web paper uses the serif stack in [reader.css](reader.css) with system controls. Do not typeset paragraphs in a pixel font.

## How to vary the pace

Open with a decision the reader can try. An early diagram should expose the simplest counterexample. When a threshold matters, draw the crossing and mark the tie. When an estimate failed, show the forecast beside the recorded outcome. Keep a proof uninterrupted when the algebra is already the shortest explanation. Read a contact sheet of the whole chapter and look for long sequences of nearly identical pages. Change the explanation before adding ornament.

The recurring visual checks are Water/Ground on page one, the gold tie in the Ground sensitivity figure, the top three Tower entries, the paired Metagross and Latios wheels, Dragonite’s empty HP gauge and the three-team loop. Navigate by topic because page breaks change. Keep the paper title and section links functional in the bound book. Use the actual ranking data when placing sprites into the web edition. A table remains usable without the game artwork in the standalone paper.

## What must stay comparable

- Rank the ordered, equipped trios tested on the same trainer lists. Sort before rounding, preserve ties, show the denominator and identify any filter. A victory in selection and a Tower streak answer different questions.
- Each radial scale starts at zero. Use five equal steps to 250 for the recorded level 50 stats, 31 for inherited values and 252 for training allocations. Label the chosen layer. Keep all six numbers and an accessible text equivalent. Area depends on axis order and has no team-strength interpretation.
- Keep [the notes](trio_notes.json) short and attach each to an actual move or ability. Describe a possibility and avoid claiming an action occurred without replay evidence. No fabricated move, portrait or perfect specimen.
- Display live values from the experiment records. A screenshot is visual review evidence only. The [ranking source](trio_guide.py) uses P80 and the saved species data. Pixel art comes from the configured local Emerald source checkout. Its license is separate from the code and has not been established here.

## Review before publishing

From the repository root run `just frontier-editions "$deps"` and open `dist/index.html` and `dist/trios.html`. For the registered gallery pass its existing archive folder as the second argument. Run `just book` and `just book-check` after changing the manuscript. Exercise [the guide tests](../tests/test_pokemon_trio_guide.py) with `POKEEMERALD_SOURCE="$deps/pokeemerald"`.

1. At 320 and 390 pixels, check both themes and a large desktop window. Read names, moves, axes and counts without zoom or horizontal scrolling. Test all three radar layers. The active member must remain identifiable.
2. Check the top ten, twenty, fifty and full list. Switch to Silver, then exclude the common pair. Make sure rank and denominator still refer to the stated field. Compare the early Dodrio entry with the later one.
3. Read the phone guide one entry at a time. Inspect paired print spreads. Verify the first, last and longest entries, no split rows and no missing move labels. Review the actual PDFs and the web page separately.
4. When a new reference changes a decision, add a row with its identifying visual feature, what it should communicate and the corresponding renderer or test. Keep the earlier rationale visible if it still explains a tradeoff.
