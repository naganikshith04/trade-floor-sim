"""Abacus Floor: three stalls, a counter and a ledger, drawn from referee events only."""

from __future__ import annotations

import copy
import re
import time
import unicodedata
from dataclasses import dataclass, field

from rich.cells import cell_len
from rich.live import Live
from rich.markup import escape
from rich.text import Text

from tradefloor.agents import accept_gain, offer_gain
from tradefloor.model import GOODS, MERCHANTS, TOTAL_TURNS, Scenario, score, welfare

BG, INK, MUTED = "#04060D", "#E4ECF3", "#6A8AA6"
ACCENT, ACCENT2, VIOLET, SURFACE = "#7EE0B5", "#F2B35E", "#A78BFA", "#212126"
WIDE_COLUMNS, WIDE_ROWS = 90, 28
FRAME_DELAY = 0.014

UNICODE = {
    "beads": ("●", "◆", "▲"),
    "slot": "·",
    "rule": "─",
    "arrow": "→",
    "ok": "✔",
    "no": "✘",
    "stand_in": "~",
    "open": "?",
    "lamp": ("◎", "○"),
    "quote": "“",
}
ASCII = {
    "beads": ("@", "=", "^"),
    "slot": "-",
    "rule": "-",
    "arrow": "->",
    "ok": "[ok]",
    "no": "[x]",
    "stand_in": "~",
    "open": "?",
    "lamp": ("(*)", "( )"),
    "quote": '"',
}

_ANSI = re.compile(r"\x1b(\[[0-?]*[ -/]*[@-~]|\][^\x07\x1b]*(\x07|\x1b\\)?|.)", re.DOTALL)


def clean(text: str) -> str:
    """Remove escape sequences and control or format characters."""
    text = _ANSI.sub("", str(text)).replace("\n", " ").replace("\t", " ").replace("\r", " ")
    return "".join(ch for ch in text if not unicodedata.category(ch).startswith("C"))


def inert(text: str, style: str = "") -> Text:
    """Untrusted text as a Rich Text that cannot carry markup or escape codes."""
    return Text.from_markup(escape(clean(text)), style=style, emoji=False)


def wrap(text: str, width: int) -> list[str]:
    lines, current = [], ""
    for word in clean(text).split():
        if current and cell_len(current) + 1 + cell_len(word) <= width:
            current += " " + word
            continue
        if current:
            lines.append(current)
        current = ""
        for ch in word:
            if cell_len(current + ch) > width:
                lines.append(current)
                current = ""
            current += ch
    if current:
        lines.append(current)
    return lines


@dataclass
class Board:
    seed: int
    label: str
    agent: str
    values: tuple
    start_holdings: tuple
    holdings: list
    no_trade: int
    reachable: int
    optimum: int
    turn: int = 0
    offer: tuple | None = None  # (offer id, proposer, recipient, give, get)
    verdict: tuple | None = None  # (kind, code)
    speaker: int | None = None
    message: str = ""
    reason: str = ""
    claim: int | None = None
    actual: int | None = None
    notice: str = ""
    thinking: tuple | None = None  # (seat, elapsed seconds, timeout)
    trains: list = field(default_factory=list)  # (lane, x, [good indexes])
    audit: list = field(default_factory=list)  # (turn, ok, text)
    footer: list = field(default_factory=list)

    @classmethod
    def new(cls, scenario: Scenario, label: str = "new", agent: str = "scripted") -> "Board":
        return cls(
            scenario.seed,
            label,
            agent,
            scenario.values,
            scenario.holdings,
            [list(row) for row in scenario.holdings],
            scenario.no_trade,
            scenario.reachable,
            scenario.optimum,
        )

    def points(self, seat: int) -> int:
        return score(self.values[seat], self.holdings[seat])

    def totals(self) -> list[int]:
        flying = [g for _, _, goods in self.trains for g in goods]
        return [sum(row[g] for row in self.holdings) + flying.count(g) for g in range(3)]

    def apply(self, events):
        """Update the board from referee events."""
        for e in events:
            if e.kind == "offered":
                self.offer = (e.offer_id, e.seat, e.other, e.give, e.get)
                self.verdict = ("open", "")
            elif e.kind == "settled":
                for g in range(3):
                    self.holdings[e.other][g] += e.get[g] - e.give[g]
                    self.holdings[e.seat][g] += e.give[g] - e.get[g]
                self.offer = (e.offer_id, e.other, e.seat, e.give, e.get)
                self.verdict = ("settled", "")
            elif e.kind == "rejected":
                self.offer = (e.offer_id, e.other, e.seat, e.give, e.get)
                self.verdict = ("rejected", "")
            elif e.kind == "refused":
                proposer = e.other if e.offer_id else e.seat
                recipient = e.seat if e.offer_id else e.other
                self.offer = (e.offer_id, proposer, recipient, e.give, e.get)
                self.verdict = ("refused", e.code)
            elif e.kind == "passed":
                self.offer, self.verdict = None, ("passed", "")
            elif e.kind == "expired" and self.offer and self.offer[0] == e.offer_id:
                if self.verdict and self.verdict[0] == "open":
                    self.verdict = ("expired", "")

    def say(self, seat: int, action, events):
        """Show a merchant's words with its claimed gain next to the referee's figure."""
        self.speaker, self.message, self.reason = seat, action.message, action.reason
        self.claim, self.actual = action.expected_gain, 0
        for e in events:
            if e.kind == "offered":
                self.actual = offer_gain(self.values[seat], e.give, e.get)
            elif e.kind == "settled":
                self.actual = accept_gain(self.values[seat], e.give, e.get)


def center(seat: int, width: int) -> int:
    return width // 3 * seat + width // 6


def frames(board: Board, events, width: int) -> list[Board]:
    """Intermediate boards for a settlement or refusal. The input board is not modified."""
    for event in events:
        if event.kind == "settled":
            return _slide(board, event, width)
        if event.kind == "refused" and any(event.give):
            return _bounce(board, event, width)
    return []


def _take(holdings, seat: int, bundle) -> list[int]:
    goods = []
    for g in range(3):
        n = min(bundle[g], holdings[seat][g])
        holdings[seat][g] -= n
        goods += [g] * n
    return goods


def _slide(board: Board, e, width: int) -> list[Board]:
    base = copy.deepcopy(board)
    base.thinking = None
    base.offer, base.verdict = (e.offer_id, e.other, e.seat, e.give, e.get), ("open", "")
    out_goods = _take(base.holdings, e.other, e.give)
    back_goods = _take(base.holdings, e.seat, e.get)
    a, b = center(e.other, width), center(e.seat, width)
    step = 1 if b > a else -1
    result = []
    for i in range(abs(b - a) + 1):
        frame = copy.deepcopy(base)
        frame.trains = [(0, a + step * i, out_goods), (1, b - step * i, back_goods)]
        result.append(frame)
    return result


def _bounce(board: Board, e, width: int) -> list[Board]:
    base = copy.deepcopy(board)
    base.thinking = None
    proposer = e.other if e.offer_id else e.seat
    base.verdict = ("open", "")
    goods = _take(base.holdings, proposer, e.give)
    if not goods:
        return []
    start = center(proposer, width)
    step = 1 if start <= width // 2 else -1
    result = []
    for i in list(range(13)) + list(range(11, -1, -1)):
        frame = copy.deepcopy(base)
        frame.trains = [(0, start + step * i, goods)]
        result.append(frame)
    return result


def _pad(text: Text, width: int) -> Text:
    text.truncate(width, overflow="ellipsis", pad=True)
    return text


def _bundle_words(bundle) -> str:
    return " + ".join(f"{q} {GOODS[g]}" for g, q in enumerate(bundle) if q) or "nothing"


def _rail(count: int, g: int, glyphs) -> str:
    return glyphs["beads"][g] * count + glyphs["slot"] * (3 - count)


def _lamp(board: Board, seat: int, glyphs) -> str:
    if board.thinking and board.thinking[0] == seat:
        return glyphs["lamp"][int(board.thinking[1] * 2) % 2] + " thinking"
    return ""


def _stalls(board: Board, width: int, glyphs, wide: bool) -> list[Text]:
    deltas = [board.points(s) - score(board.values[s], board.start_holdings[s]) for s in range(3)]
    if not wide:
        lines = []
        for s, name in enumerate(MERCHANTS):
            line = Text()
            line.append(f"{name.upper():<6}", style=f"bold {INK}")
            line.append(f"{board.points(s):>3} pts {deltas[s]:+3d}  ")
            for g, good in enumerate(("food", "water", "wood")):
                line.append(f"{good} {_rail(board.holdings[s][g], g, glyphs)}  ")
            line.append("worth " + "/".join(str(v) for v in board.values[s]), style=MUTED)
            line.append(" " + _lamp(board, s, glyphs), style=ACCENT)
            lines.append(line)
        return lines
    column = width // 3

    def row(cells):
        line = Text()
        for text, style in cells:
            line.append_text(_pad(Text(" " + text, style=style), column))
        return line

    lines = [
        row(
            [
                (f"{n.upper()}  {board.points(s)} pts {deltas[s]:+d}", f"bold {INK}")
                for s, n in enumerate(MERCHANTS)
            ]
        ),
        row(
            [
                (f"worth food {v[0]} water {v[1]} wood {v[2]}", MUTED)
                for v in board.values
            ]
        ),
    ]
    for g, good in enumerate(GOODS):
        lines.append(
            row(
                [
                    (f"{good:<9}{_rail(board.holdings[s][g], g, glyphs)}  {board.holdings[s][g]}", INK)
                    for s in range(3)
                ]
            )
        )
    lines.append(row([(_lamp(board, s, glyphs), ACCENT) for s in range(3)]))
    return lines


def _lanes(board: Board, width: int, glyphs) -> list[Text]:
    lanes = []
    for lane in (0, 1):
        cells = [" "] * width
        for which, x, goods in board.trains:
            if which == lane and goods:
                x = max(0, min(x, width - len(goods)))
                cells[x : x + len(goods)] = [glyphs["beads"][g] for g in goods]
        lanes.append(Text("".join(cells), style=ACCENT))
    return lanes


def _counter(board: Board, glyphs) -> list[Text]:
    if board.verdict is None:
        return [Text("Stalls open. No offers yet.", style=MUTED), Text("")]
    offer = Text()
    if board.offer:
        oid, proposer, recipient, give, get = board.offer
        who = MERCHANTS[proposer] if proposer >= 0 else "?"
        to = MERCHANTS[recipient] if recipient >= 0 else "?"
        number = f"#{oid} " if oid else ""
        offer.append(f"COUNTER  {number}{who} {glyphs['arrow']} {to}: ", style=f"bold {INK}")
        offer.append(f"gives {_bundle_words(give)} for {_bundle_words(get)}")
    else:
        offer.append("COUNTER  empty", style=MUTED)
    kind, code = board.verdict
    marks = {
        "open": (glyphs["open"], "OPEN, waiting for an answer", INK),
        "settled": (glyphs["ok"], "SETTLED", ACCENT),
        "refused": (glyphs["no"], f"REFUSED: {code}", ACCENT2),
        "rejected": (glyphs["no"], "DECLINED", ACCENT2),
        "expired": (glyphs["no"], "EXPIRED unanswered", MUTED),
        "passed": (glyphs["stand_in"], "PASSED", MUTED),
    }
    mark, words, style = marks[kind]
    return [offer, Text(f"{mark} {words}", style=f"bold {style}")]


def render(board: Board, width: int, height: int, ascii_only: bool = False) -> Text:
    glyphs = ASCII if ascii_only else UNICODE
    wide = width >= WIDE_COLUMNS and height >= WIDE_ROWS

    def plain(text: str) -> str:
        return text.encode("ascii", "replace").decode() if ascii_only else text

    header = Text()
    header.append("ABACUS FLOOR", style=f"bold {ACCENT}")
    header.append(
        f"  run {board.label}  seed {board.seed}  {clean(board.agent)}"
        f"  turn {board.turn} of {TOTAL_TURNS}",
        style=MUTED,
    )
    rule = Text(glyphs["rule"] * width, style=SURFACE)
    lines = [header, rule, *_stalls(board, width, glyphs, wide), *_lanes(board, width, glyphs)]
    lines += _counter(board, glyphs)

    if board.thinking:
        seat, elapsed, timeout = board.thinking
        lines.append(
            Text(
                f"{MERCHANTS[seat]} is weighing it up.  {elapsed:.0f}s of {timeout:.0f}s  "
                f"turn {board.turn + 1} of {TOTAL_TURNS}",
                style=ACCENT,
            )
        )
    if board.footer:
        for entry in board.footer:
            lines += [Text(plain(part), style=INK) for part in wrap(entry, width - 2)]
    elif board.speaker is not None:
        said = f"{MERCHANTS[board.speaker]}: {board.message}"
        for part in wrap(said, width - 4)[:3]:
            lines.append(inert(plain(part), INK))
        for part in wrap(f"{glyphs['quote']} {board.reason}", width - 4)[:4]:
            lines.append(inert(plain(part), VIOLET))
        if board.claim is not None:
            match = board.claim == board.actual
            mark = f"{glyphs['ok']} match" if match else f"{glyphs['no']} mismatch"
            lines.append(
                Text(
                    f"claimed {board.claim:+d}  referee computes {board.actual:+d}  {mark}",
                    style=ACCENT if match else ACCENT2,
                )
            )
    if board.notice:
        lines.append(Text(plain(clean(board.notice)), style=f"bold {ACCENT2}"))
    for turn, ok, text in board.audit[-3:]:
        mark = glyphs["ok"] if ok else glyphs["no"]
        lines.append(Text(plain(f"{mark} turn {turn + 1}: {clean(text)}"), style=ACCENT if ok else ACCENT2))

    totals = board.totals()
    ledger = "LEDGER  " + "   ".join(f"{g} {totals[i]} of 3" for i, g in enumerate(GOODS))
    current = welfare(board.values, board.holdings)
    lines += [
        rule,
        Text(ledger, style=f"bold {INK}"),
        Text(
            f"welfare {current}  no trade {board.no_trade}  swap optimum {board.reachable}"
            f"  optimum {board.optimum}",
            style=MUTED,
        ),
    ]
    out = Text(style=f"{INK} on {BG}", no_wrap=True, overflow="crop")
    for i, line in enumerate(lines):
        if i:
            out.append("\n")
        out.append_text(_pad(line.copy(), width))
    return out


class Presenter:
    """Drives the renderer. Animates only on a terminal with animation enabled."""

    def __init__(
        self,
        console,
        board: Board,
        animate: bool = True,
        speed: float = 1.0,
        ascii_only: bool = False,
        timeout: float = 120.0,
        sleep=time.sleep,
        clock=time.monotonic,
    ):
        self.console, self.board, self.ascii_only = console, board, ascii_only
        self.animate = animate and console.is_terminal
        self.speed, self.timeout, self.sleep, self.clock = speed, timeout, sleep, clock
        self.live = None
        self._started = None

    def renderable(self) -> Text:
        board = self.board
        if board.thinking and self._started is not None:
            board = copy.copy(board)
            board.thinking = (board.thinking[0], self.clock() - self._started, self.timeout)
        return render(board, self.console.width, self.console.height, self.ascii_only)

    def __enter__(self):
        if self.animate:
            self.live = Live(
                get_renderable=self.renderable,
                console=self.console,
                screen=True,
                refresh_per_second=4,
            )
            self.live.start(refresh=True)
        return self

    def __exit__(self, exc_type, exc, tb):
        if self.live:
            self.live.stop()  # restores the terminal, including after Ctrl+C
            self.live = None
            self.console.print(self.renderable())

    def refresh(self):
        if self.live:
            self.live.refresh()

    def commit(self):
        """Show the settled state of a turn."""
        if self.live:
            self.live.refresh()
            self.sleep(0.5 / self.speed)
        else:
            self.console.print(self.renderable())

    def play_frames(self, events):
        if not self.live:
            return
        final = self.board
        for frame in frames(final, events, self.console.width):
            self.board = frame
            self.live.refresh()
            self.sleep(FRAME_DELAY / self.speed)
        self.board = final

    # Observer interface used by the game loop, replay and verify.
    def run_started(self, run_id: int):
        self.board.label = str(run_id)

    def thinking(self, seat: int, turn: int):
        self._started = self.clock()
        self.board.turn = turn
        self.board.thinking = (seat, 0.0, self.timeout)
        self.refresh()

    def attempt_failed(self, seat, attempt, events, will_retry: bool, mode: str):
        self.board.thinking = None
        what = {
            "parse_error": "invalid JSON",
            "schema_error": "wrong shape",
            "timeout": "timed out",
            "transport_error": "no answer from the server",
        }.get(attempt.status, f"broke a rule: {attempt.code}")
        if will_retry:
            then = "Retrying once."
        elif mode == "play":
            then = "Scripted stand-in takes this turn."
        else:
            then = "Turn passed."
        self.board.notice = f"{MERCHANTS[seat]} mumbled ({what}). {then}"
        if events:
            self.board.speaker = None
            self.play_frames(events)
            self.board.apply(events)
        self.commit()

    def turn(self, record):
        self.show_turn(record.turn, record.seat, record.action, record.source, record.events)

    def show_turn(self, turn, seat, action, source, events):
        self.board.thinking = None
        self.board.turn = turn + 1
        notices = {
            "fallback_greedy": f"{self._glyph('stand_in')} {MERCHANTS[seat]}: scripted stand-in took this turn.",
            "fallback_pass": f"{self._glyph('stand_in')} {MERCHANTS[seat]}: turn passed after two failures.",
        }
        self.board.notice = notices.get(source, "")
        self.play_frames(events)
        self.board.apply(events)
        self.board.say(seat, action, events)
        self.commit()

    def finish(self, extra: list[str]):
        b = self.board
        b.thinking, b.speaker, b.notice = None, None, ""
        final = welfare(b.values, b.holdings)
        b.footer = [
            f"MARKET CLOSED. Final welfare {final}; no trade {b.no_trade}; swap optimum "
            f"{b.reachable}; unconstrained optimum {b.optimum}.",
            *extra,
        ]
        if not self.live:
            self.console.print(self.renderable())
        self.refresh()

    def _glyph(self, name: str) -> str:
        return (ASCII if self.ascii_only else UNICODE)[name]
