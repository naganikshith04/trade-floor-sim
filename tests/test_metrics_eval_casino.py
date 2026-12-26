import json
from dataclasses import asdict
from pathlib import Path

import pytest
from conftest import FakeClient

from tradefloor import evalrun, metrics
from tradefloor.casino import check, check_file
from tradefloor.cli import main, results_block
from tradefloor.model import generate_scenario, make_action
from tradefloor.ollama_agent import OllamaAgent, Settings
from tradefloor.referee import Event
from tradefloor.store import Store, canonical

ROOT = Path(__file__).resolve().parents[1]
FOOD, WATER, WOOD = (1, 0, 0), (0, 1, 0), (0, 0, 1)


def hand_log(path):
    """Seed 1: Mira (3,4,5), Tobin (4,5,3), Sefa (3,5,4); order Mira, Sefa, Tobin."""
    good = make_action("offer", to="Tobin", give=WATER, get=WOOD, expected_gain=1)
    accept = make_action("accept", offer_id=1, expected_gain=5)
    false_claim = make_action("offer", to="Sefa", give=WOOD, get=FOOD, expected_gain=3)
    idle = make_action("pass")
    turns = [
        (0, 0, good, "first", [Event("offered", 0, 1, 1, WATER, WOOD)], [("ok", "")]),
        (1, 2, idle, "fallback_pass", [Event("passed", 2)], [("parse_error", "")] * 2),
        (2, 1, accept, "first", [Event("settled", 1, 1, 0, WATER, WOOD)], [("ok", "")]),
        (3, 0, false_claim, "first", [Event("offered", 0, 2, 2, WOOD, FOOD)], [("ok", "")]),
    ]
    with Store(path) as store:
        run = store.create_run(1, "eval", "ollama:fake", prompt_hash="p1")
        for turn, seat, action, source, events, attempts in turns:
            for number, (status, code) in enumerate(attempts, 1):
                store.insert_attempt(run, turn, number, "x", status, code, latency_ms=10.0)
            store.insert_turn(
                run,
                turn,
                seat,
                action.model_dump_json(),
                source,
                canonical([asdict(e) for e in events]),
                "h",
            )
        store.finish_run(run, "h")


def test_hand_built_log_gives_exact_values(tmp_path):
    db = tmp_path / "hand.sqlite"
    hand_log(db)
    with Store(db) as store:
        report = metrics.build_report(store)
    s = report["agents"]["ollama:fake"]

    def pair(r):
        return (r["num"], r["den"])

    assert pair(s["funnel"]["parsed"]) == (3, 4)
    assert pair(s["funnel"]["schema_valid"]) == (3, 4)
    assert pair(s["funnel"]["legal"]) == (3, 4)
    assert pair(s["funnel"]["offer_accepted"]) == (1, 2)
    assert pair(s["funnel"]["proposer_better_off"]) == (1, 2)
    assert pair(s["gain_captured"]["of_unconstrained_optimum"]) == (3, 6)
    assert pair(s["gain_captured"]["of_swap_optimum"]) == (3, generate_scenario(1).reachable - 36)
    assert s["worst_off_change"] == {"minimum": 0, "mean": 0}
    assert pair(s["loss_making_accepts"]) == (0, 1)
    assert pair(s["claims"]["offer_sign"]) == (1, 2)
    assert pair(s["claims"]["offer_exact"]) == (1, 2)
    assert pair(s["claims"]["accept_sign"]) == (1, 1)
    assert pair(s["claims"]["accept_exact"]) == (0, 1)
    assert (s["retries"], s["fallbacks"], s["timeouts"], s["transport_errors"]) == (1, 1, 0, 0)
    assert s["median_call_ms"] == 10.0
    assert "3/4 (75.0%)" in metrics.to_markdown(report)
    assert json.loads(metrics.to_json(report))["prompt_hash"] == "p1"


def test_empty_denominator_prints_na():
    assert metrics.show(metrics.rate(0, 0)) == "n/a (0/0)"


def test_report_command_writes_markdown(tmp_path):
    db = tmp_path / "hand.sqlite"
    hand_log(db)
    out = tmp_path / "REPORT.md"
    assert main(["report", str(db), "--out", str(out)]) == 0
    assert "Metrics by agent" in out.read_text(encoding="utf-8")


def test_report_refuses_mixed_prompts(tmp_path):
    db = tmp_path / "mix.sqlite"
    with Store(db) as store:
        store.create_run(1, "eval", "ollama:a", prompt_hash="p1")
        store.create_run(1, "eval", "ollama:b", prompt_hash="p2")
        with pytest.raises(metrics.MixedPromptError):
            metrics.build_report(store)


def test_runner_resumes_without_duplicates(tmp_path):
    reply = make_action("pass").model_dump_json()
    meta = {"prompt_hash": "p1"}
    quiet = lambda line: None  # noqa: E731
    with Store(tmp_path / "e.sqlite") as store:
        stop = FakeClient([reply] * 20 + [KeyboardInterrupt()], default=reply)
        agent = OllamaAgent(stop, Settings())
        with pytest.raises(KeyboardInterrupt):
            evalrun.run_eval(store, [1, 2], "ollama:fake", lambda: [agent] * 3, meta, quiet)
        agent = OllamaAgent(FakeClient(default=reply), Settings())
        evalrun.run_eval(store, [1, 2], "ollama:fake", lambda: [agent] * 3, meta, quiet)
        keys = [(r["agent"], r["seed"]) for r in store.runs()]
        assert len(keys) == len(set(keys)) == 10
        assert all(r["complete"] for r in store.runs())
        assert evalrun.run_eval(store, [1, 2], None, log=quiet) == 0
        report = metrics.build_report(store)
    splits = {(p["baseline"], p["split"]) for p in report["paired"]}
    assert ("never-lose", "all") in splits
    assert "does not beat NeverLose" in metrics.to_markdown(report)


def test_bootstrap_is_reproducible():
    diffs = [0.1, -0.2, 0.4, 0.0, 0.3]
    assert metrics.bootstrap_interval(diffs, 7) == metrics.bootstrap_interval(diffs, 7)
    low, high = metrics.bootstrap_interval([0.5] * 4)
    assert low == high == 0.5


def test_seed_files_and_frozen_prompt(tmp_path):
    held = evalrun.load_seeds(ROOT / "eval" / "heldout_seeds.txt")
    dev = evalrun.load_seeds(ROOT / "eval" / "dev_seeds.txt")
    assert len(held) == 30 and not set(held) & set(dev)
    lock = tmp_path / "prompt.lock"
    evalrun.freeze_prompt(lock, "abc")
    evalrun.freeze_prompt(lock, "abc")
    with pytest.raises(metrics.MixedPromptError):
        evalrun.freeze_prompt(lock, "def")


FIXTURE = ROOT / "tests" / "fixtures" / "casino_synthetic.json"


def test_fixture_recomputes_to_recorded_points():
    report = check_file(FIXTURE)
    assert (report.checked, report.matched, report.mismatches) == (2, 2, [])
    assert sum(report.skipped.values()) == 1
    assert any("skipped because" in line for line in report.lines())


def test_corrupted_copy_is_a_mismatch(tmp_path):
    data = json.loads(FIXTURE.read_text(encoding="utf-8"))
    data[0]["participant_info"]["mturk_agent_1"]["outcomes"]["points_scored"] += 1
    assert len(check(data).mismatches) == 1
    path = tmp_path / "bad.json"
    path.write_text(json.dumps(data), encoding="utf-8")
    assert main(["casino-check", str(path)]) == 1


def test_readme_results_block_matches_report(tmp_path):
    db = ROOT / "eval" / "results.sqlite"
    if not db.is_file():
        db = tmp_path / "empty.sqlite"
        Store(db).close()
    with Store(db) as store:
        block = results_block(metrics.to_markdown(metrics.build_report(store)))
    readme = (ROOT / "README.md").read_text(encoding="utf-8").replace("\r\n", "\n")
    assert block in readme
