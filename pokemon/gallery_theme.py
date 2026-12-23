"""Apply the system color preference to published gallery pages."""

STYLE = """<style id="gallery-system-theme">
@media screen and (prefers-color-scheme: dark) {
 :root {color-scheme:dark!important;--ink:#edf5ef;--foreground:#edf5ef;
 --paper:#182f32;--background:#101f23;--line:#55716b;--sub:#bfd0c9;
 --muted:#bfd0c9;--mint:#8ce4bc;--purple:#c2acf2;--green:#84dfbd;
 --blue:#a4c7ff;--orange:#ffbc97}
 html,body {background:#101f23!important;color:#edf5ef!important}
 main {background:#101f23!important;color:#edf5ef!important}
 header,footer {background:#14292f!important;color:#edf5ef!important}
 section,article,.panel,.row,.guide,.review,.card,.team-example,
 .teamRow,.identity,.tiles>div,pre,code {background:#182f32!important;
 color:#edf5ef!important;border-color:#55716b!important}
 h1,h2,h3,p,label,th,td,small,.note,.sub,.rank,.tag,.number,.id,
 .limit,.badge,.teamRow span,.survival-card p:last-child,#summary {
 color:#edf5ef!important}
 small,.note,.sub,.rank,.survival-card p:last-child {color:#bfd0c9!important}
 a,summary,.guide dt,article strong {color:#97e9c3!important}
 select,input,textarea,button {color:#edf5ef!important;background:#203b3e!important;
 border-color:#78978d!important}
 option {background:#203b3e;color:#edf5ef}
 button[aria-pressed=true],.active {outline:2px solid #f4ce73;outline-offset:-2px}
 :focus-visible {outline:3px solid #f4ce73!important;outline-offset:3px}
 td,th,.scroll th:first-child,.scroll td:first-child {background:#203b3e!important}
 .call,.answer,.case {background:#40391f!important;color:#fff1bf!important}
 .team,.roster,.example-mons {background-color:#203b3e!important;background-image:none!important}
 .bar,.track,.survival-bar {background:#425955!important}
 .rail {background:linear-gradient(to right,#3b3152 49.5%,#cbdcd5 49.5% 50.5%,#254d41 50.5%)!important}
 .rail i {background:#e5f1eb!important}.rail b {background:#a4c7ff!important}
 .learned,.learned b {color:#92e8c2!important}
 .original,.original b {color:#d8bfff!important}
 .survival-bar i {background:#83dfbb!important}
 .track i {filter:brightness(1.8)}
 .count b {color:#edf5ef!important}
 /* Figures retain their authored palette and axes. Never invert portraits or plots. */
 .figure div,article img {background:#f4f6ed}
}
</style>"""


def theme(html: str) -> str:
    """Insert one final stylesheet without changing data or figure colors."""
    if 'id="gallery-system-theme"' in html:
        return html
    for closing in ("</body>", "</html>"):
        if closing in html:
            return html.replace(closing, STYLE + closing, 1)
    return html + STYLE
