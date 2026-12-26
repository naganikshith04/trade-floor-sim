import copy

import pytest
from hypothesis import given
from hypothesis import strategies as st
from pydantic import ValidationError

from tradefloor.agents import BASELINES, accept_gain, baseline_seats, offer_gain
from tradefloor.game import play_game
from tradefloor.model import MERCHANTS, TOTAL_TURNS, Action, generate_scenario, make_action, welfare
from tradefloor.referee import REASON_CODES, Offer, State, apply, current_seat, initial_state

EVEN = ((1, 1, 1), (1, 1, 1), (1, 1, 1))
VALUES = ((5, 4, 3), (3, 5, 4), (4, 3, 5))
FOOD, WATER, WOOD = (1, 0, 0), (0, 1, 0), (0, 0, 1)


def state(holdings=EVEN, offers=(), next_id=1, turn=0):
    return State(holdings, (0, 1, 2), 0, turn, offers, next_id)


def offer(to="Tobin", give=FOOD, get=WATER):
    return make_action("offer", to=to, give=give, get=get)


def accept(oid):
    return make_action("accept", offer_id=oid)


SHORT = ((0, 1, 1), (2, 1, 1), (1, 1, 1))
CASES = [
    ("insufficient_inventory", state(SHORT), offer()),
    ("counterparty_short", state(), offer(get=(0, 2, 0))),
    ("self_trade", state(), offer(to="Mira")),
    ("empty_side", state(), offer(get=(0, 0, 0))),
    ("same_good_both_sides", state(), offer(give=FOOD, get=FOOD)),
    ("unknown_recipient", state(), offer(to="Nobody")),
    ("stale_offer", state(next_id=2), accept(1)),
    ("unknown_offer", state(), accept(9)),
    ("not_your_offer", state(offers=(Offer(1, 1, 2, FOOD, WATER),), next_id=2), accept(1)),
    ("open_offer_exists", state(offers=(Offer(1, 0, 2, FOOD, WATER),), next_id=2), offer()),
]


@pytest.mark.parametrize("code,before,action", CASES, ids=[c[0] for c in CASES])
def test_each_reason_code(code, before, action):
    after, events = apply(before, 0, action)
    assert after == before
    assert [(e.kind, e.code) for e in events] == [("refused", code)]


def test_every_reason_code_is_covered():
    assert {c[0] for c in CASES} == set(REASON_CODES)


def test_accept_rechecks_both_sides():
    pending = (Offer(1, 2, 0, FOOD, WATER),)
    proposer_empty = state(((1, 1, 1), (2, 1, 1), (0, 1, 1)), pending, 2)
    assert apply(proposer_empty, 0, accept(1))[1][0].code == "counterparty_short"
    accepter_empty = state(((1, 0, 1), (1, 2, 1), (1, 1, 1)), pending, 2)
    assert apply(accepter_empty, 0, accept(1))[1][0].code == "insufficient_inventory"


def test_offer_expires_after_recipients_turn():
    s, _ = apply(state(), 0, offer(to="Tobin"))
    s, events = apply(s, 1, make_action("pass"))
    assert [e.kind for e in events] == ["passed", "expired"]
    assert s.offers == ()
    assert apply(s, 2, accept(1))[1][0].code == "stale_offer"


def test_loss_making_trade_is_legal():
    s, _ = apply(state(), 0, offer(give=FOOD, get=WOOD))
    s, events = apply(s, 1, accept(1))
    assert events[0].kind == "settled"
    assert offer_gain(VALUES[0], FOOD, WOOD) < 0


def test_three_swap_line_reaches_45():
    script = [
        offer("Tobin", WATER, FOOD),  # Mira
        accept(1),  # Tobin
        make_action("pass"),  # Sefa
        offer("Sefa", WOOD, FOOD),  # Mira
        make_action("pass"),  # Tobin
        accept(2),  # Sefa
        make_action("pass"),  # Mira
        offer("Sefa", WOOD, WATER),  # Tobin
        accept(3),  # Sefa
    ]
    s = state()
    for action in script:
        s, events = apply(s, current_seat(s), action)
        assert events[0].kind != "refused"
    assert s.holdings == ((3, 0, 0), (0, 3, 0), (0, 0, 3))
    assert welfare(VALUES, s.holdings) == 45


def test_turn_cap():
    s = state(turn=TOTAL_TURNS)
    with pytest.raises(ValueError):
        apply(s, current_seat(s), make_action("pass"))


bundles = st.tuples(*[st.integers(0, 3)] * 3)
actions = st.builds(
    make_action,
    st.sampled_from(["offer", "accept", "reject", "pass"]),
    to=st.sampled_from([*MERCHANTS, "Nobody"]),
    offer_id=st.integers(0, 6),
    give=bundles,
    get=bundles,
)


@given(st.integers(0, 20), st.lists(actions, max_size=60))
def test_property_conservation_and_immutability(seed, sequence):
    s = initial_state(generate_scenario(seed))
    for action in sequence:
        if s.turn >= TOTAL_TURNS:
            break
        before = copy.deepcopy(s)
        after, events = apply(s, current_seat(s), action)
        assert s == before
        assert [sum(h[g] for h in after.holdings) for g in range(3)] == [3, 3, 3]
        assert min(min(h) for h in after.holdings) >= 0
        if events[0].kind == "refused":
            assert len(events) == 1 and events[0].code in REASON_CODES
            assert after == before
        s = after


VALID = make_action("pass").model_dump()


@pytest.mark.parametrize("bad", ["5", True, 5.0, -1])
def test_quantities_are_not_coerced(bad):
    import json

    with pytest.raises(ValidationError):
        Action.model_validate_json(json.dumps({**VALID, "give_food": bad}))


def test_extra_key_and_long_text_rejected():
    import json

    for extra in ({"surprise": 1}, {"message": "x" * 161}, {"reason": "x" * 241}):
        with pytest.raises(ValidationError):
            Action.model_validate_json(json.dumps({**VALID, **extra}))


def test_baselines_are_legal_and_careful_over_200_seeds():
    scenarios = [generate_scenario(seed) for seed in range(200)]
    for name in BASELINES:
        for sc in scenarios:
            records = play_game(sc, baseline_seats(name, sc.seed), "eval")
            assert len(records) == TOTAL_TURNS
            for r in records:
                assert [a.status for a in r.attempts] == ["ok"]
                if name in ("never-lose", "greedy"):
                    for e in r.events:
                        if e.kind == "offered":
                            assert offer_gain(sc.values[r.seat], e.give, e.get) >= 0
                        if e.kind == "settled":
                            assert accept_gain(sc.values[r.seat], e.give, e.get) >= 0
