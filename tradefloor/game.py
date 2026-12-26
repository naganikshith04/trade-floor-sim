"""The turn loop: ask, adjudicate, retry once, then fall back."""

from __future__ import annotations

import json
import time
from dataclasses import dataclass
from random import Random

from pydantic import ValidationError

from tradefloor.agents import AgentTimeout, AgentTransportError, Greedy, Observation
from tradefloor.model import MERCHANTS, TOTAL_TURNS, Action, Bundle, Scenario, make_action
from tradefloor.referee import Event, State, apply, current_seat, initial_state

MODES = ("play", "eval")


@dataclass(frozen=True)
class Attempt:
    number: int
    raw: str
    status: str  # ok, parse_error, schema_error, illegal, timeout, transport_error
    code: str = ""
    latency_ms: float = 0.0
    eval_count: int | None = None
    done_reason: str = ""


@dataclass(frozen=True)
class TurnRecord:
    turn: int
    seat: int
    action: Action
    source: str  # first, retry, fallback_greedy, fallback_pass
    events: tuple[Event, ...]
    state: State
    attempts: tuple[Attempt, ...]


def adjudicate(state: State, seat: int, raw: str):
    """Return (status, code, action or None, events) for a raw reply without advancing state."""
    try:
        json.loads(raw)
    except (ValueError, RecursionError):
        return "parse_error", "", None, ()
    try:
        action = Action.model_validate_json(raw)
    except ValidationError:
        return "schema_error", "", None, ()
    _, events = apply(state, seat, action)
    if events[0].kind == "refused":
        return "illegal", events[0].code, None, events
    return "ok", "", action, events


def fallback(state: State, seat: int, values: Bundle, seed: int, mode: str) -> tuple[Action, str]:
    """In eval mode the turn passes, so scripted play never adds to a model's score."""
    if mode == "eval":
        return make_action("pass", reason="Fallback pass."), "fallback_pass"
    stand_in = Greedy(Random(seed * 1000 + state.turn))
    return stand_in.choose(Observation(seat, values, state)), "fallback_greedy"


def play_game(scenario: Scenario, agents, mode: str = "play", observer=None, on_turn=None):
    if mode not in MODES:
        raise ValueError(f"unknown mode {mode!r}")
    state = initial_state(scenario)
    history: list[Event] = []
    spoken: list[tuple[int, str]] = []
    records = []
    for turn in range(TOTAL_TURNS):
        seat = current_seat(state)
        attempts: list[Attempt] = []
        accepted = None
        feedback = ""
        for number in (1, 2):
            if observer:
                observer.thinking(seat, turn)
            observation = Observation(
                seat=seat,
                values=scenario.values[seat],
                state=state,
                events=tuple(history[-6:]),
                messages=tuple((MERCHANTS[s], m) for s, m in spoken[-6:] if s != seat)[-4:],
                feedback=feedback,
                attempt=number,
                scenario_seed=scenario.seed,
            )
            started = time.monotonic()
            events: tuple[Event, ...] = ()
            try:
                reply = agents[seat].act(observation)
            except (AgentTimeout, AgentTransportError) as exc:
                status = "timeout" if isinstance(exc, AgentTimeout) else "transport_error"
                attempt = Attempt(
                    number,
                    "",
                    status,
                    type(exc.__cause__ or exc).__name__,
                    (time.monotonic() - started) * 1000,
                )
            else:
                status, code, action, events = adjudicate(state, seat, reply.raw)
                attempt = Attempt(
                    number,
                    reply.raw,
                    status,
                    code,
                    reply.latency_ms,
                    reply.eval_count,
                    reply.done_reason,
                )
                if status == "ok":
                    accepted = action
            attempts.append(attempt)
            if accepted is not None:
                break
            feedback = attempt.code if status == "illegal" else status
            if observer:
                observer.attempt_failed(seat, attempt, events, number == 1, mode)
        if accepted is None:
            accepted, source = fallback(state, seat, scenario.values[seat], scenario.seed, mode)
        else:
            source = "first" if len(attempts) == 1 else "retry"
        state, events = apply(state, seat, accepted)
        record = TurnRecord(turn, seat, accepted, source, events, state, tuple(attempts))
        records.append(record)
        history.extend(events)
        if accepted.message:
            spoken.append((seat, accepted.message))
        if on_turn:
            on_turn(record)
        if observer:
            observer.turn(record)
    return records
