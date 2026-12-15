// print (default): US letter. phone: a narrow page that a phone shows at reading size,
// compiled with sys input edition=phone. html: compiled with format "html"; drawings
// become inline SVG through html.frame, everything else becomes plain HTML.
#let edition = sys.inputs.at("edition", default: "print")
#let phone = edition == "phone"
#let vis(x) = context if target() == "html" { box(html.frame(x)) } else { x }    // inline drawing
#let visb(x) = context if target() == "html" { html.frame(x) } else { x }         // block drawing
// shrink something too wide for the text column (phone pages only)
#let fitw(x) = layout(size => {
  let w = measure(x).width
  if w > size.width { scale(size.width / w * 100%, reflow: true, x) } else { x }
})
// phone pages: lay something out as if the column were w wide, then scale it to fit
#let wide(x, w: 4.8in) = if not phone { x } else { layout(size => {
  let m = measure(x, width: w)
  if m.width > size.width { scale(size.width / m.width * 100%, reflow: true, block(width: m.width, x)) } else { x }
}) }

// HTML edition: one style sheet, inlined, so the page is a single self-contained file
// A table.header becomes <thead>. Only tables without one should style their first body row as a header.
#let html-css = (
  ":root { color-scheme: light;}",
  "body { max-width: 42rem; margin: 0 auto; padding: 1.2rem 1.1rem 4rem; font-family: \"Iowan Old Style\", \"Palatino Linotype\", Palatino, Georgia, serif; font-size: 1.12rem; line-height: 1.55; color: #161616; background: #fff;}",
  "h1 { font-size: 2rem; line-height: 1.2; text-align: center; margin: 1.2rem 0 0.4rem;}",
  "p.subtitle { text-align: center; font-style: italic; margin: 0;}",
  "p.date { text-align: center; color: #666; font-size: 0.9rem; margin: 0.3rem 0 1.6rem;}",
  "h2 { font-size: 1.45rem; margin: 2.2rem 0 0.6rem; line-height: 1.25;}",
  "h3 { font-size: 1.15rem; margin: 1.6rem 0 0.5rem;}",
  "p { margin: 0.7rem 0;}",
  "a { color: #0072B2; text-decoration: none;}",
  "a:hover { text-decoration: underline;}",
  "svg { max-width: 100%; height: auto !important; vertical-align: middle;}",
  "svg[style*=\"display: block\"] { margin: 0.8rem auto;}",
  "figure { margin: 1.6rem 0; text-align: center; overflow-x: auto;}",
  "figure.thm, figure:has(div.thm) { text-align: left;}",
  "figcaption { font-size: 0.9rem; color: #444; margin-top: 0.5rem; text-align: center;}",
  "table { border-collapse: collapse; margin: 0.4rem auto; font-size: 0.9rem; line-height: 1.35; border-top: 1.5px solid #222; border-bottom: 1.5px solid #222;}",
  "td, th { padding: 0.25rem 0.55rem; text-align: left; vertical-align: top;}",
  "tr:first-child td, tr:first-child th { font-weight: 600; border-bottom: 1px solid #222;}",
  "aside.box { border-left: 4px solid; padding: 0.6rem 0.95rem; margin: 1.3rem 0; border-radius: 0 5px 5px 0; font-size: 1rem; line-height: 1.45;}",
  "aside.idea { background: #fdf6e7; border-color: #E69F00;}",
  "aside.tryit { background: #f0f1f3; border-color: #5b6770;}",
  "aside.box p { margin: 0.35rem 0;}",
  ".boxlabel { font-size: 0.78rem; font-weight: 700; letter-spacing: 0.06em; margin-right: 0.45em;}",
  "aside.idea .boxlabel { color: #8a5a00;}",
  "aside.tryit .boxlabel { color: #3d464d;}",
  "pre { text-align: left; overflow-x: auto; font-size: 0.78rem; line-height: 1.45; background: #fafafa; border: 1px solid #ddd; border-radius: 4px; padding: 0.7rem 0.8rem;}",
  "code { font-size: 0.9em; overflow-wrap: anywhere;}",
  "pre code { overflow-wrap: normal;}",
  "math { font-size: 1.06em; font-family: \"STIX Two Math\", \"Latin Modern Math\", \"Cambria Math\", math;}",
  "math[display=\"block\"] { margin: 0.9rem 0; overflow-x: auto; overflow-y: hidden;}",
  "ul, ol { padding-left: 1.4rem;}",
  "li { margin: 0.25rem 0;}",
  ".thm { margin: 1.2rem 0;}",
  "blockquote.epigraph { margin: 0.2rem 0 1.4rem auto; max-width: 30rem; text-align: right; font-style: italic; font-size: 0.95rem;}",
  "p.mnote { font-size: 0.88rem; font-style: italic; color: #555; margin-left: 1.2rem;}",
  "blockquote.epigraph footer { font-style: normal; font-size: 0.85rem; color: #555;}",
  "thead th { font-weight: 600;}",
  "thead tr:last-child th { border-bottom: 1px solid #222;}",
  "thead + tbody tr:first-child td { font-weight: normal; border-bottom: none;}",
  "body { overflow-wrap: break-word;}",
).join(" ")
