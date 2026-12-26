"""SQLite run log with a hash chain, and verification that needs no model.

`verify` shows that the referee's outcomes follow from the recorded replies. It does not show that
a model would generate those replies again, and it is not tamper-proof against someone who
rewrites the whole chain.
"""

from __future__ import annotations

import hashlib
import json
import sqlite3
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path

from tradefloor import REFEREE_VERSION
from tradefloor.game import TurnRecord, adjudicate, fallback, play_game
from tradefloor.model import TOTAL_TURNS, Scenario, generate_scenario
from tradefloor.referee import Event, State, apply, current_seat, initial_state

SCHEMA = """
CREATE TABLE IF NOT EXISTS runs (
    id INTEGER PRIMARY KEY, seed INTEGER NOT NULL, mode TEXT NOT NULL, agent TEXT NOT NULL,
    config TEXT NOT NULL, referee_version TEXT NOT NULL, model TEXT NOT NULL,
    model_digest TEXT NOT NULL, ollama_version TEXT NOT NULL, prompt_hash TEXT NOT NULL,
    started_at TEXT NOT NULL, complete INTEGER NOT NULL, final_hash TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS attempts (
    run_id INTEGER NOT NULL, turn INTEGER NOT NULL, number INTEGER NOT NULL, raw TEXT NOT NULL,
    status TEXT NOT NULL, code TEXT NOT NULL, latency_ms REAL NOT NULL, eval_count INTEGER,
    done_reason TEXT NOT NULL, PRIMARY KEY (run_id, turn, number));
CREATE TABLE IF NOT EXISTS turns (
    run_id INTEGER NOT NULL, turn INTEGER NOT NULL, seat INTEGER NOT NULL, action TEXT NOT NULL,
    source TEXT NOT NULL, events TEXT NOT NULL, hash TEXT NOT NULL, PRIMARY KEY (run_id, turn));
"""


def canonical(obj) -> str:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=True)


def _sha(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def events_json(events) -> str:
    return canonical([asdict(e) for e in events])


def events_from_json(text: str) -> tuple[Event, ...]:
    return tuple(
        Event(**{**d, "give": tuple(d["give"]), "get": tuple(d["get"])}) for d in json.loads(text)
    )


def genesis_hash(seed: int, mode: str, referee_version: str, scenario: Scenario) -> str:
    return _sha(canonical([seed, mode, referee_version, asdict(scenario)]))


def turn_hash(previous: str, state: State, events) -> str:
    return _sha(previous + canonical(asdict(state)) + events_json(events))


class Store:
    def __init__(self, path, create: bool = True):
        if not create and not Path(path).is_file():
            raise FileNotFoundError(f"no database at {path}")
        self.conn = sqlite3.connect(path, autocommit=False)
        self.conn.row_factory = sqlite3.Row
        self.conn.executescript(SCHEMA)
        self.conn.commit()
        self._previous: dict[int, str] = {}

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()

    def close(self):
        self.conn.close()

    def create_run(
        self,
        seed: int,
        mode: str,
        agent: str,
        config: dict | None = None,
        model: str = "",
        model_digest: str = "",
        ollama_version: str = "",
        prompt_hash: str = "",
    ) -> int:
        cursor = self.conn.execute(
            "INSERT INTO runs (seed, mode, agent, config, referee_version, model, model_digest,"
            " ollama_version, prompt_hash, started_at, complete, final_hash)"
            " VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 0, '')",
            (
                seed,
                mode,
                agent,
                canonical(config or {}),
                REFEREE_VERSION,
                model,
                model_digest,
                ollama_version,
                prompt_hash,
                datetime.now(timezone.utc).isoformat(timespec="seconds"),
            ),
        )
        self.conn.commit()
        run_id = cursor.lastrowid
        self._previous[run_id] = genesis_hash(seed, mode, REFEREE_VERSION, generate_scenario(seed))
        return run_id

    def insert_attempt(
        self,
        run_id,
        turn,
        number,
        raw,
        status,
        code="",
        latency_ms=0.0,
        eval_count=None,
        done_reason="",
    ):
        self.conn.execute(
            "INSERT INTO attempts VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
            (run_id, turn, number, raw, status, code, latency_ms, eval_count, done_reason),
        )

    def insert_turn(self, run_id, turn, seat, action, source, events, digest):
        self.conn.execute(
            "INSERT INTO turns VALUES (?, ?, ?, ?, ?, ?, ?)",
            (run_id, turn, seat, action, source, events, digest),
        )

    def record_turn(self, run_id: int, record: TurnRecord):
        digest = turn_hash(self._previous[run_id], record.state, record.events)
        for a in record.attempts:
            self.insert_attempt(
                run_id,
                record.turn,
                a.number,
                a.raw,
                a.status,
                a.code,
                a.latency_ms,
                a.eval_count,
                a.done_reason,
            )
        self.insert_turn(
            run_id,
            record.turn,
            record.seat,
            record.action.model_dump_json(),
            record.source,
            events_json(record.events),
            digest,
        )
        self.conn.commit()
        self._previous[run_id] = digest

    def finish_run(self, run_id: int, final_hash: str | None = None):
        self.conn.execute(
            "UPDATE runs SET complete = 1, final_hash = ? WHERE id = ?",
            (self._previous.get(run_id, "") if final_hash is None else final_hash, run_id),
        )
        self.conn.commit()

    def delete_run(self, run_id: int):
        for sql in (
            "DELETE FROM attempts WHERE run_id = ?",
            "DELETE FROM turns WHERE run_id = ?",
            "DELETE FROM runs WHERE id = ?",
        ):
            self.conn.execute(sql, (run_id,))
        self.conn.commit()

    def runs(self):
        return self.conn.execute("SELECT * FROM runs ORDER BY id").fetchall()

    def run(self, run_id: int):
        row = self.conn.execute("SELECT * FROM runs WHERE id = ?", (run_id,)).fetchone()
        if row is None:
            raise LookupError(f"no run {run_id} in this database")
        return row

    def turns(self, run_id: int):
        return self.conn.execute(
            "SELECT * FROM turns WHERE run_id = ? ORDER BY turn", (run_id,)
        ).fetchall()

    def attempts(self, run_id: int):
        return self.conn.execute(
            "SELECT * FROM attempts WHERE run_id = ? ORDER BY turn, number", (run_id,)
        ).fetchall()


def record_game(
    store: Store, scenario: Scenario, agents, mode: str, agent: str, observer=None, **meta
) -> int:
    """Play a game, committing each turn. An interruption leaves the run marked incomplete."""
    run_id = store.create_run(scenario.seed, mode, agent, **meta)
    if observer is not None:
        observer.run_started(run_id)
    play_game(
        scenario, agents, mode, observer=observer, on_turn=lambda r: store.record_turn(run_id, r)
    )
    store.finish_run(run_id)
    return run_id


@dataclass
class VerifyResult:
    ok: bool
    incomplete: bool = False
    turn: int | None = None  # first divergent turn, zero-based
    reason: str = ""
    audit: list = field(default_factory=list)  # (turn, ok, events)


class _Divergence(Exception):
    pass


def _verify_turn(state, scenario, run, row, attempts):
    seat = current_seat(state)
    if row["seat"] != seat:
        raise _Divergence(f"actor is seat {row['seat']}, turn order says {seat}")
    numbers = [a["number"] for a in attempts]
    if numbers not in ([1], [1, 2]):
        raise _Divergence(f"attempt rows are {numbers}, expected [1] or [1, 2]")
    action = None
    for a in attempts:
        if action is not None:
            raise _Divergence("a reply was retried after it had already been accepted")
        if a["status"] in ("timeout", "transport_error"):
            if a["raw"]:
                raise _Divergence(f"attempt {a['number']} is {a['status']} but has a reply")
            continue
        status, code, parsed, _ = adjudicate(state, seat, a["raw"])
        if (status, code) != (a["status"], a["code"]):
            raise _Divergence(
                f"attempt {a['number']} re-adjudicates as {status} {code}".rstrip()
                + f", recorded {a['status']} {a['code']}".rstrip()
            )
        action = parsed
    if action is None:
        if len(attempts) != 2:
            raise _Divergence("a failed first attempt has no retry row")
        action, source = fallback(state, seat, scenario.values[seat], run["seed"], run["mode"])
    else:
        source = "first" if len(attempts) == 1 else "retry"
    if row["source"] != source:
        raise _Divergence(f"source is {row['source']}, expected {source}")
    if row["action"] != action.model_dump_json():
        raise _Divergence("stored action differs from the action the replies produce")
    new_state, events = apply(state, seat, action)
    if row["events"] != events_json(events):
        raise _Divergence("stored events differ from the referee's events")
    return new_state, events


def verify(store: Store, run_id: int) -> VerifyResult:
    run = store.run(run_id)
    scenario = generate_scenario(run["seed"])
    result = VerifyResult(ok=False)
    if run["referee_version"] != REFEREE_VERSION:
        result.turn = 0
        result.reason = f"recorded by referee version {run['referee_version']}"
        return result
    rows = {r["turn"]: r for r in store.turns(run_id)}
    attempts: dict[int, list] = {}
    for a in store.attempts(run_id):
        attempts.setdefault(a["turn"], []).append(a)
    state = initial_state(scenario)
    previous = genesis_hash(run["seed"], run["mode"], run["referee_version"], scenario)
    for turn in range(TOTAL_TURNS):
        row = rows.get(turn)
        if row is None:
            if run["complete"] or any(t > turn for t in rows):
                result.turn, result.reason = turn, "turn row is missing"
                result.audit.append((turn, False, ()))
                return result
            result.incomplete = True
            result.reason = f"run was interrupted after {turn} of {TOTAL_TURNS} turns"
            return result
        try:
            state, events = _verify_turn(state, scenario, run, row, attempts.get(turn, []))
            previous = turn_hash(previous, state, events)
            if row["hash"] != previous:
                raise _Divergence("hash does not match")
        except _Divergence as exc:
            result.turn, result.reason = turn, str(exc)
            result.audit.append((turn, False, ()))
            return result
        result.audit.append((turn, True, events))
    extra = sorted(t for t in set(rows) | set(attempts) if not 0 <= t < TOTAL_TURNS)
    if extra:
        result.turn, result.reason = extra[0], "rows exist beyond the turn cap"
        return result
    if not run["complete"]:
        result.incomplete = True
        result.reason = "run was not marked complete"
        return result
    if run["final_hash"] != previous:
        result.turn, result.reason = TOTAL_TURNS - 1, "final hash does not match"
        return result
    result.ok = True
    return result
