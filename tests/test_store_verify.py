import pytest

from tradefloor.agents import Agent, Greedy, Reply, baseline_seats
from tradefloor.cli import main
from tradefloor.model import generate_scenario, make_action
from tradefloor.store import Store, record_game, verify


class Fake(Agent):
    """Greedy, except that it mumbles on the second turn."""

    def __init__(self):
        self.inner = Greedy()

    def act(self, observation):
        if observation.state.turn == 1:
            return Reply("not json")
        return self.inner.act(observation)


def record(path):
    with Store(path) as store:
        return record_game(store, generate_scenario(1), [Fake()] * 3, "eval", "fake")


def tamper(path, sql, params=()):
    with Store(path) as store:
        store.conn.execute(sql, params)
        store.conn.commit()


def test_untouched_run_verifies(tmp_path, capsys):
    db = str(tmp_path / "a.sqlite")
    run = record(db)
    with Store(db) as store:
        assert verify(store, run).ok
    assert main(["verify", str(run), "--db", db, "--no-anim"]) == 0
    assert "VERIFIED" in capsys.readouterr().out
    assert main(["replay", str(run), "--db", db, "--no-anim"]) == 0


OTHER = make_action("pass", message="edited").model_dump_json()
TAMPERS = [
    ("raw reply", "UPDATE attempts SET raw = ? WHERE turn = 0", (OTHER,), 0),
    ("stored action", "UPDATE turns SET action = ? WHERE turn = 3", (OTHER,), 3),
    ("hash", "UPDATE turns SET hash = 'f00' WHERE turn = 5", (), 5),
    ("events", "UPDATE turns SET events = '[]' WHERE turn = 4", (), 4),
    ("status", "UPDATE attempts SET status = 'ok' WHERE turn = 1 AND number = 1", (), 1),
    ("retry row", "DELETE FROM attempts WHERE turn = 1 AND number = 2", (), 1),
    ("turn row", "DELETE FROM turns WHERE turn = 7", (), 7),
    ("last turn", "DELETE FROM turns WHERE turn = 17", (), 17),
    ("seed", "UPDATE runs SET seed = 2", (), 0),
    ("final hash", "UPDATE runs SET final_hash = 'f00'", (), 17),
]


@pytest.mark.parametrize("name,sql,params,turn", TAMPERS, ids=[t[0] for t in TAMPERS])
def test_tampering_names_the_turn(tmp_path, capsys, name, sql, params, turn):
    db = str(tmp_path / "t.sqlite")
    run = record(db)
    tamper(db, sql, params)
    with Store(db) as store:
        result = verify(store, run)
    assert not result.ok and result.turn == turn
    assert main(["verify", str(run), "--db", db, "--no-anim"]) != 0
    assert f"FAILED at turn {turn + 1}" in capsys.readouterr().out


class Interrupts(Agent):
    def __init__(self):
        self.calls = 0
        self.inner = baseline_seats("greedy", 1)[0]

    def act(self, observation):
        self.calls += 1
        if self.calls > 4:
            raise KeyboardInterrupt
        return self.inner.act(observation)


def test_interrupted_run_is_incomplete(tmp_path, capsys):
    db = str(tmp_path / "i.sqlite")
    with Store(db) as store, pytest.raises(KeyboardInterrupt):
        record_game(store, generate_scenario(1), [Interrupts()] * 3, "play", "fake")
    with Store(db) as store:
        result = verify(store, 1)
    assert result.incomplete and not result.ok
    assert main(["verify", "1", "--db", db, "--no-anim"]) == 2
    assert "INCOMPLETE" in capsys.readouterr().out


def test_sample_then_verify(tmp_path):
    db = str(tmp_path / "sample.sqlite")
    assert main(["sample", "--db", db]) == 0
    assert main(["verify", "1", "--db", db, "--no-anim", "--ascii"]) == 0


def test_missing_database_is_one_line(tmp_path, capsys):
    assert main(["replay", "1", "--db", str(tmp_path / "none.sqlite")]) == 1
    assert capsys.readouterr().err.startswith("error: no database")
