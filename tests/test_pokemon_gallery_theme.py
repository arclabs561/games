from pathlib import Path

from pokemon.gallery_theme import theme


def test_all_gallery_templates_preserve_content_and_accept_theme():
    for path in (Path(__file__).parents[1] / "pokemon").glob("*.html"):
        original = path.read_text()
        result = theme(original)
        assert theme(result) == result
        start = result.index('<style id="gallery-system-theme">')
        end = result.index("</style>", start) + len("</style>")
        assert result[:start] + result[end:] == original
        assert "prefers-color-scheme: dark" in result
        assert "@media screen" in result
