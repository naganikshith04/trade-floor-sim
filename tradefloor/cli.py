"""Command line: python -m tradefloor <command>."""

from __future__ import annotations

import argparse
import io
import json
import os
import sys
from pathlib import Path

from rich.console import Console

from tradefloor import evalrun, metrics
from tradefloor.agents import BASELINES, baseline_seats
from tradefloor.casino import check_file
from tradefloor.game import adjudicate
from tradefloor.model import MERCHANTS, Action, generate_scenario
from tradefloor.ollama_agent import (
    OllamaAgent,
    SetupError,
    make_client,
    preflight,
    prompt_hash,
    run_meta,
    settings_from_env,
)
from tradefloor.referee import apply, initial_state
from tradefloor.store import Store, events_from_json, record_game, verify
from tradefloor.ui import Board, Presenter, render

RESULTS_START, RESULTS_END = "<!-- results:start -->", "<!-- results:end -->"


def _positive(text: str) -> float:
    value = float(text)
    if not 0 < value <= 1000:
        raise argparse.ArgumentTypeError("must be between 0 and 1000")
    return value


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="tradefloor",
        description="LLM merchants negotiate; a deterministic referee keeps the books.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    view = argparse.ArgumentParser(add_help=False)
    view.add_argument("--no-anim", action="store_true", help="print each turn without motion")
    view.add_argument("--speed", type=_positive, default=1.0, help="animation speed multiplier")
    view.add_argument("--ascii", action="store_true", help="ASCII characters only")

    play = sub.add_parser("play", parents=[view], help="play and record one game")
    play.add_argument("--seed", type=int, default=1)
    play.add_argument("--agent", choices=["ollama", *BASELINES], default="ollama")
    play.add_argument("--model", help="Ollama model tag (default: TRADEFLOOR_MODEL)")
    play.add_argument("--db", default="tradefloor.sqlite")

    for name, text in (
        ("replay", "show a recorded run without a model"),
        ("verify", "re-adjudicate a recorded run and check its hashes"),
    ):
        p = sub.add_parser(name, parents=[view], help=text)
        p.add_argument("run", type=int)
        p.add_argument("--db", default="tradefloor.sqlite")
        if name == "replay":
            p.add_argument("--svg", help="also save the final frame as an SVG screenshot")

    sample = sub.add_parser("sample", help="record a scripted sample game (no model needed)")
    sample.add_argument("--db", default="sample.sqlite")

    report = sub.add_parser("report", help="metrics computed from a run database")
    report.add_argument("db")
    report.add_argument("--format", choices=["terminal", "json", "md"], default="terminal")
    report.add_argument("--out", help="write Markdown (or JSON for .json) to this file")
    report.add_argument("--update-readme", help="rewrite the results block in this README")

    ev = sub.add_parser("eval", help="run the model and baselines over a seed file")
    ev.add_argument("--seeds", required=True)
    ev.add_argument("--db", required=True)
    ev.add_argument("--model")
    ev.add_argument("--freeze", help="file that pins the prompt hash")
    ev.add_argument("--baselines-only", action="store_true")

    casino = sub.add_parser("casino-check", help="check point arithmetic against CaSiNo deals")
    casino.add_argument("path")

    sub.add_parser("prompt-hash", help="print the hash of the current model prompt")
    return parser


def make_console() -> Console:
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8", errors="replace")
    return Console(no_color=bool(os.environ.get("NO_COLOR")) or None)


def _presenter(console, board, args, timeout=120.0) -> Presenter:
    return Presenter(
        console,
        board,
        animate=not args.no_anim,
        speed=args.speed,
        ascii_only=args.ascii,
        timeout=timeout,
    )


def _verify_command(run_id: int, db: str) -> str:
    return f"Check it: python -m tradefloor verify {run_id} --db {db}"


def cmd_play(args, console) -> int:
    scenario = generate_scenario(args.seed)
    meta, timeout = {}, 120.0
    if args.agent == "ollama":
        settings = settings_from_env(args.model)
        client = make_client(settings)
        meta = run_meta(settings, preflight(client, settings))
        agents = [OllamaAgent(client, settings)] * 3
        label, timeout = metrics.MODEL_PREFIX + settings.model, settings.timeout
    else:
        agents, label = baseline_seats(args.agent, args.seed), args.agent
    board = Board.new(scenario, agent=label)
    with Store(args.db) as store:
        with _presenter(console, board, args, timeout) as presenter:
            run_id = record_game(
                store, scenario, agents, "play", label, observer=presenter, **meta
            )
            presenter.finish([_verify_command(run_id, args.db)])
    return 0


def _walk(store: Store, run_id: int, presenter: Presenter, limit: int | None = None):
    """Feed recorded turns to the renderer, re-deriving refusals with the referee."""
    run = store.run(run_id)
    state = initial_state(generate_scenario(run["seed"]))
    attempts = store.attempts(run_id)
    for row in store.turns(run_id):
        if limit is not None and row["turn"] >= limit:
            break
        if row["turn"] != state.turn:
            raise ValueError(f"turn {state.turn + 1} is missing; run verify")
        mine = [a for a in attempts if a["turn"] == row["turn"]]
        for a in mine:
            if a["status"] != "ok":
                events = ()
                if a["status"] == "illegal":
                    events = adjudicate(state, row["seat"], a["raw"])[3]
                presenter.attempt_failed(
                    row["seat"], _Recorded(a), events, a["number"] == 1, run["mode"]
                )
        action = Action.model_validate_json(row["action"])
        state, _ = apply(state, row["seat"], action)
        presenter.show_turn(
            row["turn"], row["seat"], action, row["source"], events_from_json(row["events"])
        )


class _Recorded:
    def __init__(self, row):
        self.status, self.code = row["status"], row["code"]


def cmd_replay(args, console) -> int:
    with Store(args.db, create=False) as store:
        run = store.run(args.run)
        board = Board.new(generate_scenario(run["seed"]), str(args.run), run["agent"])
        with _presenter(console, board, args) as presenter:
            _walk(store, args.run, presenter)
            if run["complete"]:
                presenter.finish([_verify_command(args.run, args.db)])
        if not run["complete"]:
            console.print("This run is incomplete: it was interrupted.")
    if args.svg:
        width = 100
        recorder = Console(record=True, width=width, height=30, file=io.StringIO())
        recorder.print(render(board, width, 30, args.ascii))
        recorder.save_svg(args.svg, title="tradefloor")
    return 0


def cmd_verify(args, console) -> int:
    with Store(args.db, create=False) as store:
        result = verify(store, args.run)
        run = store.run(args.run)
        board = Board.new(generate_scenario(run["seed"]), str(args.run), run["agent"])
        with _presenter(console, board, args) as presenter:
            for turn, ok, events in result.audit:
                text = "replayed, hash match" if ok else result.reason
                board.audit.append((turn, ok, text))
                if ok:
                    board.turn = turn + 1
                    presenter.play_frames(events)
                    board.apply(events)
                    if presenter.live:
                        presenter.commit()
            if not presenter.live:
                presenter.commit()  # print the final floor once
    for turn, ok, _ in result.audit:
        mark = ("[ok]" if ok else "[x]") if args.ascii else ("✔" if ok else "✘")
        detail = "replayed, hash match" if ok else result.reason
        console.print(f"{mark} turn {turn + 1}: {detail}", markup=False, highlight=False)
    if result.ok:
        console.print("VERIFIED: every outcome follows from the recorded replies.")
        return 0
    if result.incomplete:
        console.print(f"INCOMPLETE: {result.reason}", markup=False)
        return 2
    console.print(
        f"FAILED at turn {result.turn + 1}: {result.reason}", markup=False, highlight=False
    )
    return 1


def cmd_sample(args, console) -> int:
    with Store(args.db) as store:
        run_id = record_game(
            store, generate_scenario(1), baseline_seats("greedy", 1), "play", "greedy"
        )
    console.print(f"Recorded run {run_id} in {args.db}", markup=False, highlight=False)
    console.print(_verify_command(run_id, args.db), markup=False, highlight=False)
    return 0


def results_block(markdown: str) -> str:
    return f"{RESULTS_START}\n{markdown.strip()}\n{RESULTS_END}"


def cmd_report(args, console) -> int:
    with Store(args.db, create=False) as store:
        report = metrics.build_report(store)
    if args.out:
        as_json = args.out.endswith(".json")
        text = metrics.to_json(report) if as_json else metrics.to_markdown(report)
        Path(args.out).write_text(text, encoding="utf-8")
    if args.update_readme:
        readme = Path(args.update_readme)
        text = readme.read_text(encoding="utf-8")
        if RESULTS_START not in text or RESULTS_END not in text:
            raise ValueError("the README has no results markers")
        head = text.split(RESULTS_START)[0]
        tail = text.split(RESULTS_END, 1)[1]
        readme.write_text(
            head + results_block(metrics.to_markdown(report)) + tail, encoding="utf-8"
        )
    if args.format == "json":
        sys.stdout.write(metrics.to_json(report))
    elif args.format == "md":
        sys.stdout.write(metrics.to_markdown(report))
    else:
        metrics.print_tables(report, console)
    return 0


def cmd_eval(args, console) -> int:
    seeds = evalrun.load_seeds(args.seeds)
    label = agents = meta = None
    if not args.baselines_only:
        settings = settings_from_env(args.model)
        client = make_client(settings)
        meta = run_meta(settings, preflight(client, settings))
        if args.freeze:
            evalrun.freeze_prompt(args.freeze, meta["prompt_hash"])
        label = metrics.MODEL_PREFIX + settings.model
        agent = OllamaAgent(client, settings)

        def agents():
            return [agent] * len(MERCHANTS)

    with Store(args.db) as store:
        played = evalrun.run_eval(
            store,
            seeds,
            label,
            agents,
            meta,
            log=lambda line: console.print(line, markup=False, highlight=False),
        )
    console.print(f"Played {played} games into {args.db}", markup=False, highlight=False)
    return 0


def cmd_casino(args, console) -> int:
    report = check_file(args.path)
    for line in report.lines():
        console.print(line, markup=False, highlight=False)
    return 1 if report.mismatches else 0


def cmd_prompt_hash(args, console) -> int:
    console.print(prompt_hash(settings_from_env()), highlight=False, soft_wrap=True)
    return 0


COMMANDS = {
    "play": cmd_play,
    "replay": cmd_replay,
    "verify": cmd_verify,
    "sample": cmd_sample,
    "report": cmd_report,
    "eval": cmd_eval,
    "casino-check": cmd_casino,
    "prompt-hash": cmd_prompt_hash,
}


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    console = make_console()
    try:
        return COMMANDS[args.command](args, console)
    except KeyboardInterrupt:
        print("Interrupted. The run is recorded as incomplete.", file=sys.stderr)
        return 130
    except (
        SetupError,
        FileNotFoundError,
        LookupError,
        ValueError,
        json.JSONDecodeError,
        metrics.MixedPromptError,
    ) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
