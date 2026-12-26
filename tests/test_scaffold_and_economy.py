import socket
import subprocess
import sys

import pytest
from conftest import NetworkBlocked

from tradefloor.model import (
    all_allocations,
    generate_scenario,
    reachable_optimum,
    unconstrained_optimum,
    welfare,
)

FIXTURE_VALUES = ((5, 4, 3), (3, 5, 4), (4, 3, 5))
FIXTURE_HOLDINGS = ((1, 1, 1), (1, 1, 1), (1, 1, 1))


def test_cli_help_lists_subcommands():
    done = subprocess.run(
        [sys.executable, "-m", "tradefloor", "--help"], capture_output=True, text=True
    )
    assert done.returncode == 0
    for name in ("play", "replay", "verify", "report", "eval", "casino-check", "sample"):
        assert name in done.stdout


def test_sockets_are_blocked():
    with socket.socket() as s, pytest.raises(NetworkBlocked):
        s.connect(("127.0.0.1", 11434))


def test_hand_fixture_optima():
    assert welfare(FIXTURE_VALUES, FIXTURE_HOLDINGS) == 36
    assert unconstrained_optimum(FIXTURE_VALUES) == 45
    assert reachable_optimum(FIXTURE_VALUES, FIXTURE_HOLDINGS) == 45


def test_there_are_1000_allocations():
    allocations = list(all_allocations())
    assert len(set(allocations)) == 1000


def test_golden_scenario_for_seed_1():
    sc = generate_scenario(1)
    assert sc.values == ((3, 4, 5), (4, 5, 3), (3, 5, 4))
    assert sc.holdings == ((1, 1, 1), (1, 1, 1), (1, 1, 1))
    assert sc.order == (0, 2, 1)
    assert sc.start == 0
    assert (sc.no_trade, sc.optimum, sc.kind) == (36, 42, "contested")
    assert 36 < sc.reachable <= 42


def test_scenarios_are_deterministic_and_ordered():
    kinds = set()
    for seed in range(60):
        sc = generate_scenario(seed)
        assert sc == generate_scenario(seed)
        assert sc.no_trade < sc.reachable <= sc.optimum
        assert [sum(h[g] for h in sc.holdings) for g in range(3)] == [3, 3, 3]
        kinds.add(sc.kind)
    assert kinds == {"complementary", "contested"}
