"""The puzzles should stand alone and deal the same cards as the studies."""

import json
import re
from itertools import zip_longest

import pytest
from printed_scores import exhaustive_best

from boggle.board import CLASSIC_CUBES, CUBES
from chess_ratings import calendar, trajectories
from egyptian_ratscrew.census import THREE_JACKS
from freecell import home_choice
from freecell.deals import ms_deal, name, parse_card
from freecell.rules import apply, replay, start
from mastermind import fallout3
from tenzi import speed
from tools.read_questions import ROOT, build, study_passage


@pytest.fixture(scope="module")
def book():
    return build()


def problem(book, slug):
    return book.split(f'<article id="{slug}"', 1)[1].split("<details", 1)[0]


def test_featured_puzzles_and_worked_examples_have_separate_routes(book):
    contents = book.split('<section id="contents"', 1)[1].split("</section>", 1)[0]
    puzzles, examples = [
        re.findall(r'<li><a href="#(\w+)">', group)
        for group in re.findall(r"<ol>(.*?)</ol>", contents, re.S)
    ]
    invitations = re.findall(
        r"\(QUESTIONS.md#([\w-]+)\)", (ROOT / "README.md").read_text().split("## Studies")[0]
    )
    assert puzzles and examples
    assert [slug.replace("_", "-") for slug in puzzles] == invitations
    chapters = re.findall(r'<article id="(\w+)"[^>]*>(.*?)</article>', book, re.S)
    order = [slug for slug, _ in chapters]
    assert order == puzzles + examples and len(set(order)) == len(order)
    by_slug = dict(chapters)
    for group in (puzzles, examples):
        route = ["contents", *group, "contents"]
        for i, slug in enumerate(group, 1):
            body = by_slug[slug]
            assert re.findall(r"<summary>(.*?)</summary>", body)[:2] == ["Hint", "Answer"]
            assert re.findall("<details[^>]*>", body) == [
                '<details class="hint">',
                '<details class="answer">',
                '<details class="study">',
            ]
            assert re.findall(r'href="#(\w+)"', body) == [route[i - 1], route[i + 1]]
    assert "<script" not in book and "<math " in book
    assert all(link.startswith(("#", "https://")) for link in re.findall(' href="([^"]+)"', book))
    assert set(re.findall(' href="#([^"]+)"', book)) <= set(re.findall(' id="([^"]+)"', book))
    images = re.findall(' src="([^"]+)"', book)
    assert images and all(src.startswith("data:image/") for src in images)


def test_linked_studies_travel_with_the_answers(book):
    assert "Multiplying that zero" in book
    tenzi_study = book.split('id="tenzi"', 1)[1].split('class="study"', 1)[1].split("</article>")[0]
    assert "3.662416%" in tenzi_study
    assert "Only the blue five can raise the score" in book
    assert "Paper · Phone edition" not in book
    assert "data:image/svg+xml;base64," in book.split('id="boggle"', 1)[1].split("</article>")[0]
    assert "&lt;!--" not in book
    with pytest.raises(ValueError, match="Missing or empty"):
        study_passage("boggle/README.md#unknown", "boggle")


def test_tiles_and_nuts_match_the_physical_puzzles(book):
    dice = re.findall(r"<b>(.*?)</b>", problem(book, "boggle"))
    assert dice == ["".join(face.capitalize() for face in cube) for cube in CUBES]
    word = book.split('id="boggle"', 1)[1].split("</article>", 1)[0]
    classic = re.findall(r"([A-Z]*)<strong>([A-Z])</strong>([A-Z]*)", word)
    assert "".join(letter for _, letter, _ in classic) == "CUPCAKE"
    cubes = {tuple("".join(parts).lower()) for parts in classic}
    assert len(cubes) == 7 and cubes.issubset(CLASSIC_CUBES)
    nuts = json.loads((ROOT / "drive_ya_nuts/twenty.json").read_text())["nuts"]
    rows = re.findall(r"<b>([A-G])</b>(.*?)</div>", problem(book, "drive_ya_nuts"))
    assert [letter for letter, _ in rows] == list("ABCDEFG")
    assert [[int(n) for n in re.findall(r"<span>(\d)</span>", row)] for _, row in rows] == nuts


def test_two_nines_and_three_jacks(book):
    def hands(slug):
        rows = re.findall(r"<figure><span>(.*?)</span>", problem(book, slug))
        return [re.findall(r"<b>(.*?)</b>", row) for row in rows]

    assert hands("egyptian_ratscrew") == [list(map(str, hand)) for hand in THREE_JACKS]
    hand, center = hands("erase")
    assert hand.count("1") == hand.count("9") == center.count("9") == 1
    hand.remove("1")

    def leftover():
        return sum(
            exhaustive_best(hand.count(a), hand.count(b), center.count(a), center.count(b))
            for a, b in zip("1234", "9876", strict=True)
        )

    assert leftover() == 1
    hand.remove("9")
    assert leftover() == 0


def test_word_game_has_one_winning_opener(book):
    words = re.findall(r"<b>(.*?)</b>", problem(book, "mastermind"))
    table = fallout3.likeness_table(words)
    scores = fallout3.most_cracked(table, attempts=3)
    assert [word for word, score in zip(words, scores, strict=True) if score == 6] == ["MARE"]
    for guess, group, replies in (
        ("CARD", ["NAIL", "WALK", "TAPE"], [4, 1, 1]),
        ("MARE", ["NAIL", "DOVE", "WALK"], [4, 0, 1]),
    ):
        three = fallout3.partition(table, words.index(guess), range(6))[1]
        assert [words[i] for i in three] == group
        assert [table[words.index("NAIL")][i] for i in three] == replies


def test_tenzi_conditional_roll_and_costs(book):
    chapter = book.split('id="tenzi"', 1)[1].split("</article>", 1)[0]
    better = sum(p for n, p in speed.after_inspection(4).items() if n > 4)
    assert better.numerator == 1 and f"One chance in {better.denominator}" in chapter
    rules = speed.inspection_means()
    assert f"{float(rules[2, 3, 4][0]):.3f} rolls" in chapter
    costs = {rule: r + s / 10 for rule, (r, s) in rules.items()}
    assert min(costs, key=costs.__getitem__) == (2, 3)
    for rule in [(2, 3), (), (2, 3, 4)]:
        assert f"{float(costs[rule]):.3f}" in chapter
    record = json.loads((ROOT / "tenzi/results.json").read_text())["speed"]["inspection_races"]
    assert f"{record['fixed']['23']['score']:.2%}" in chapter


def test_identical_blitz_gains_with_both_colors(book):
    chapter = book.split('id="chess_ratings"', 1)[1].split("</article>", 1)[0]
    for white in (True, False):
        for rd in (60, 200):
            after = trajectories.implied_deviation(30, 1500, 1500, 1, white, rd)
            assert after is not None and f"{after:.1f}" in chapter
            assert (after >= 110) == (white and rd == 200)


def test_clock_after_ten_draws(book):
    player = calendar.NEW
    for game in range(10):
        player = calendar.play(player, 0.5, game, 1)
    assert not player.provisional
    minutes = round(calendar.days_until_provisional(player) * 24 * 60)
    assert divmod(9 * 60 + minutes, 60) == (17, 8)
    assert "5:08 p.m." in book.split('id="chess_ratings"', 1)[1].split("</article>", 1)[0]


def test_position_and_direct_winning_move(book):
    record = json.loads(home_choice.RESULTS.read_text())
    win = next(entry for entry in record["wins"] if entry["hold"] == "3D")
    line = [tuple(m) for m in win["line"]]
    rules = home_choice.RULES
    deal = ms_deal(home_choice.DEAL)
    pos = start(rules, deal)
    for move in line[:9]:
        pos = apply(rules, pos, move)
    cards = re.findall(r'<span class="(?:red|black)">(.*?)</span>', problem(book, "freecell"))
    symbols = str.maketrans({"T": "10", "C": "♣", "D": "♦", "H": "♥", "S": "♠"})
    assert cards == [
        name(c).translate(symbols) if c is not None else ""
        for row in zip_longest(*pos[0])
        for c in row
    ]
    # The stored line parks the 2 in the cell first. The puzzle plays it directly.
    direct = [(parse_card("2C"), parse_card("3D")), (parse_card("JS"), parse_card("QD"))]
    assert replay(rules, deal, line[:9] + direct + line[12:])
