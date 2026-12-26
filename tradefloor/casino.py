"""External check of the point arithmetic against human deals in CaSiNo's JSON layout.

This validates `score` only, not the barter referee or any model.
"""

from __future__ import annotations

import hashlib
import json
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path

from tradefloor.model import GOODS, POINTS, UNITS, score

WALK_AWAY_POINTS = 5


class Skip(Exception):
    pass


@dataclass
class CasinoReport:
    checked: int = 0
    matched: int = 0
    mismatches: list = field(default_factory=list)  # (dialogue id, agent, expected, recorded)
    skipped: Counter = field(default_factory=Counter)

    def lines(self) -> list[str]:
        out = [
            f"dialogues checked: {self.checked}",
            f"matched: {self.matched}",
            f"mismatched: {len({m[0] for m in self.mismatches})}",
            f"skipped: {sum(self.skipped.values())}",
        ]
        out += [f"  skipped because {why}: {n}" for why, n in sorted(self.skipped.items())]
        out += [
            f"  mismatch in dialogue {d} for {a}: recomputed {e}, recorded {r}"
            for d, a, e, r in self.mismatches
        ]
        return out


def _integer(value) -> int:
    if isinstance(value, int) and not isinstance(value, bool):
        return value
    if isinstance(value, str) and value.strip().isdigit():
        return int(value.strip())
    raise Skip("a value is not a whole number")


def _bundle(issues) -> tuple[int, int, int]:
    by_name = {str(k).lower(): _integer(v) for k, v in issues.items()}
    if set(by_name) != set(GOODS) or not all(0 <= q <= UNITS for q in by_name.values()):
        raise Skip("a deal does not list three goods with 0 to 3 units")
    return tuple(by_name[g] for g in GOODS)


def _values(participant) -> tuple[int, int, int]:
    by_good = {str(good).lower(): POINTS[level] for level, good in participant["value2issue"].items()}
    return tuple(by_good[g] for g in GOODS)


def _expected_points(dialogue) -> dict:
    people = dialogue["participant_info"]
    if len(people) != 2:
        raise Skip("there are not exactly two participants")
    logs = dialogue["chat_logs"]
    endings = [
        i for i, m in enumerate(logs) if m.get("text") in ("Accept-Deal", "Reject-Deal", "Walk-Away")
    ]
    if not endings:
        raise Skip("there is no deal or walk-away record")
    end = endings[-1]
    if logs[end]["text"] == "Walk-Away":
        return {agent: WALK_AWAY_POINTS for agent in people}
    if logs[end]["text"] == "Reject-Deal":
        raise Skip("the last deal was rejected")
    deals = [m for m in logs[:end] if m.get("text") == "Submit-Deal"]
    if not deals or deals[-1]["id"] == logs[end]["id"]:
        raise Skip("the accepted deal has no matching submission")
    submitter, accepter = deals[-1]["id"], logs[end]["id"]
    task = deals[-1]["task_data"]
    mine, theirs = _bundle(task["issue2youget"]), _bundle(task["issue2theyget"])
    return {
        submitter: score(_values(people[submitter]), mine),
        accepter: score(_values(people[accepter]), theirs),
    }


def check(dialogues) -> CasinoReport:
    report = CasinoReport()
    for index, dialogue in enumerate(dialogues):
        try:
            expected = _expected_points(dialogue)
            recorded = {
                agent: _integer(dialogue["participant_info"][agent]["outcomes"]["points_scored"])
                for agent in expected
            }
        except Skip as why:
            report.skipped[str(why)] += 1
            continue
        except (KeyError, TypeError, AttributeError):
            report.skipped["a required field is missing or has the wrong type"] += 1
            continue
        report.checked += 1
        wrong = [a for a in expected if expected[a] != recorded[a]]
        if not wrong:
            report.matched += 1
        for agent in wrong:
            report.mismatches.append(
                (dialogue.get("dialogue_id", index), agent, expected[agent], recorded[agent])
            )
    return report


def check_file(path) -> CasinoReport:
    """Check a JSON file, verifying its recorded SHA-256 when a lock file sits next to it."""
    path = Path(path)
    data = path.read_bytes()
    lock = path.with_suffix(".lock.json")
    if lock.is_file():
        recorded = json.loads(lock.read_text(encoding="utf-8"))["sha256"]
        if hashlib.sha256(data).hexdigest() != recorded:
            raise ValueError(f"{path.name} does not match the SHA-256 recorded in {lock.name}")
    dialogues = json.loads(data.decode("utf-8"))
    if not isinstance(dialogues, list):
        raise ValueError("expected a JSON list of dialogues")
    return check(dialogues)
