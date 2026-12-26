import io

import pytest
from rich.console import Console

from tradefloor.agents import baseline_seats
from tradefloor.game import play_game
from tradefloor.model import generate_scenario, make_action
from tradefloor.referee import Event
from tradefloor.ui import ASCII, UNICODE, Board, Presenter, clean, frames, render

SIZES = [(100, 30), (80, 24)]
FOOD, WATER = (1, 0, 0), (0, 1, 0)
SETTLED = Event("settled", 1, 1, 0, FOOD, WATER)
REFUSED = Event("refused", 0, 0, 1, FOOD, WATER, "counterparty_short")


def draw(board, width, height, ascii_only=False):
    console = Console(record=True, width=width, height=height, file=io.StringIO())
    console.print(render(board, width, height, ascii_only))
    return console.export_text()


def beads(text, glyphs=UNICODE):
    return [text.count(g) for g in glyphs["beads"]]


def new_board():
    return Board.new(generate_scenario(1), "1", "scripted")


def long_words(board):
    action = make_action("pass", message="haggle " * 22, reason="because " * 30)
    board.say(0, action, ())


@pytest.mark.parametrize("width,height", SIZES)
def test_states_fit_and_keep_bead_totals(width, height):
    empty = new_board()
    opened = new_board()
    opened.apply([Event("offered", 0, 1, 1, FOOD, WATER)])
    long_words(opened)
    settled = new_board()
    settled.apply([SETTLED])
    long_words(settled)
    refused = new_board()
    refused.apply([REFUSED])
    long_words(refused)
    fallback = new_board()
    fallback.notice = "~ Sefa: scripted stand-in took this turn."
    long_words(fallback)
    expectations = [
        (empty, "Stalls open. No offers yet."),
        (opened, "OPEN"),
        (settled, "SETTLED"),
        (refused, "REFUSED: counterparty_short"),
        (fallback, "scripted stand-in"),
    ]
    for board, words in expectations:
        text = draw(board, width, height)
        lines = text.rstrip("\n").split("\n")
        assert words in text
        assert len(lines) <= height
        assert max(len(line.rstrip()) for line in lines) <= width
        assert "…" not in text
        assert beads(text) == [3, 3, 3]
        assert "LEDGER" in text and "optimum" in text


def test_loading_state():
    board = new_board()
    board.thinking = (1, 4.0, 120.0)
    text = draw(board, 100, 30)
    assert "Tobin is weighing it up." in text and "4s of 120s" in text and "turn 1 of 18" in text


def test_model_text_is_inert():
    board = new_board()
    nasty = "\x1b[31mred\x1b[0m [bold]x[/bold] [link=http://a]y[/link] \x07:smile:"
    board.say(0, make_action("pass", message=nasty, reason="[/]"), ())
    text = draw(board, 100, 30)
    assert "red [bold]x[/bold] [link=http://a]y[/link] :smile:" in text
    assert "\x1b" not in text and "\x07" not in text
    assert clean("a\x1b]0;title\x07b\u202ec") == "abc"


@pytest.mark.parametrize("event", [SETTLED, REFUSED])
@pytest.mark.parametrize("width", [100, 80])
def test_every_frame_conserves_beads(event, width):
    board = new_board()
    sequence = frames(board, [event], width)
    assert len(sequence) > 10
    for frame in sequence:
        assert frame.totals() == [3, 3, 3]
        assert beads(draw(frame, width, 30)) == [3, 3, 3]
    assert board.holdings == [[1, 1, 1]] * 3  # frames never change the source board


def test_no_animation_for_unconfirmed_events():
    assert frames(new_board(), [Event("offered", 0, 1, 1, FOOD, WATER)], 100) == []


def test_no_anim_reaches_same_final_render_without_sleeping():
    sc = generate_scenario(3)
    records = play_game(sc, baseline_seats("greedy", 3), "play")
    finals, naps = [], []
    for animate in (True, False):
        console = Console(
            width=100, height=30, file=io.StringIO(), force_terminal=True, color_system=None
        )
        slept = []
        board = Board.new(sc, "1", "greedy")
        with Presenter(console, board, animate=animate, speed=1000, sleep=slept.append) as p:
            for record in records:
                p.turn(record)
            p.finish([])
        finals.append(draw(p.board, 100, 30))
        naps.append(len(slept))
    assert finals[0] == finals[1]
    assert naps[0] > 0 and naps[1] == 0


def test_non_tty_is_plain_and_ascii_mode_is_ascii():
    console = Console(width=80, height=24, file=io.StringIO(), force_terminal=False)
    assert Presenter(console, new_board(), animate=True).animate is False
    board = new_board()
    board.apply([SETTLED])
    text = draw(board, 80, 24, ascii_only=True)
    text.encode("ascii")
    assert beads(text, ASCII) == [3, 3, 3]
