"""The terminal game (mastermind/play.py), played through its prompts."""

from itertools import product

import pytest

from mastermind import play
from mastermind.mastermind import score

CODES = list(product(range(1, 7), repeat=4))


def type_in(monkeypatch, lines):
    """Answer each prompt with the next line, then with end of input."""
    lines = iter(lines)

    def answer(prompt=""):
        try:
            line = next(lines)
        except StopIteration:
            raise EOFError from None
        print(prompt + line)
        return line

    monkeypatch.setattr("builtins.input", answer)


def test_every_secret_is_cracked_within_five_guesses(monkeypatch, capsys):
    """A truthful player always gets an answer, and never sees a sixth guess."""
    for secret in CODES:

        def truthful(prompt, secret=secret):
            guess = tuple(int(d) for d in prompt.split(": ")[1][:4])
            return "{} {}".format(*score(secret, guess))

        monkeypatch.setattr("builtins.input", truthful)
        assert play.be_cracked()
        turns = int(capsys.readouterr().out.rsplit("Cracked in ", 1)[1].split()[0])
        assert turns <= 5


def test_conflicting_replies_are_reported(monkeypatch, capsys):
    # No pegs for 1123 rules out 1, 2 and 3; no pegs for 4456 then rules out everything.
    type_in(monkeypatch, ["0 0", "0 0"])
    assert not play.be_cracked()
    assert "No code fits all of those replies" in capsys.readouterr().out


def test_guessing_a_hidden_code(monkeypatch, capsys):
    type_in(monkeypatch, ["9999", "1111", "1222", "6232"])
    assert play.crack((6, 2, 3, 2), hints=True)
    out = capsys.readouterr().out
    assert "Type 4 digits from 1 to 6" in out  # and the bad line used no guess
    assert "625 codes still fit" in out and "48 codes still fit" in out
    assert "You cracked it in 3 guesses." in out


def test_ten_wrong_guesses_reveal_the_code(monkeypatch, capsys):
    type_in(monkeypatch, ["1111"] * 10)
    assert not play.crack((6, 2, 3, 2))
    assert "The code was 6232." in capsys.readouterr().out


def test_end_of_input_quits_without_a_traceback(monkeypatch, capsys):
    type_in(monkeypatch, [])
    play.main([])
    assert "Bye." in capsys.readouterr().out


@pytest.mark.parametrize("text", ["", "3 1", "5 0", "2 3", "1", "one two", "1 2 3"])
def test_impossible_replies_are_refused(text):
    assert play.parse_reply(text) is None


def test_replies_and_codes_are_read_leniently():
    assert play.parse_reply("1 2") == play.parse_reply("1,2") == play.parse_reply(" 12 ") == (1, 2)
    assert play.parse_code("1123") == play.parse_code(" 1 1 2 3 ") == (1, 1, 2, 3)
    assert play.parse_code("1127") is play.parse_code("112") is None


def test_every_reply_the_game_can_give_is_accepted():
    for guess in ((1, 1, 1, 1), (1, 1, 1, 2), (1, 1, 2, 2), (1, 1, 2, 3), (1, 2, 3, 4)):
        for reply in {score(code, guess) for code in CODES}:
            assert play.parse_reply("{} {}".format(*reply)) == reply


def test_readme_transcript(monkeypatch, capsys):
    """The README's sample game is what the program prints for that secret and those guesses."""
    readme = (play.TREES.parents[1] / "README.md").read_text()
    shown = readme.split("$ uv run python -m mastermind.play --hints\n", 1)[1].split("```", 1)[0]
    type_in(monkeypatch, ["1123", "1415", "1256", "1161", "6116"])
    assert play.crack((6, 1, 1, 6), hints=True)
    assert capsys.readouterr().out == shown
