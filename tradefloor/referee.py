"""Pure referee: immutable state in, new state and events out. No I/O, no knowledge of priorities."""

from __future__ import annotations

from dataclasses import dataclass, replace

from tradefloor.model import (
    MERCHANTS,
    TOTAL_TURNS,
    Action,
    Bundle,
    Holdings,
    Scenario,
    move,
    sub_bundles,
)

REASON_CODES = (
    "insufficient_inventory",
    "counterparty_short",
    "self_trade",
    "empty_side",
    "same_good_both_sides",
    "unknown_recipient",
    "stale_offer",
    "unknown_offer",
    "not_your_offer",
    "open_offer_exists",
)


@dataclass(frozen=True)
class Offer:
    id: int
    proposer: int
    recipient: int
    give: Bundle
    get: Bundle


@dataclass(frozen=True)
class State:
    holdings: Holdings
    order: tuple[int, int, int]
    start: int
    turn: int = 0
    offers: tuple[Offer, ...] = ()
    next_offer_id: int = 1


@dataclass(frozen=True)
class Event:
    """`seat` acted; `other` is the counterparty. `give`/`get` are from the proposer's side."""

    kind: str  # offered, settled, rejected, expired, passed, refused
    seat: int
    offer_id: int = 0
    other: int = -1
    give: Bundle = (0, 0, 0)
    get: Bundle = (0, 0, 0)
    code: str = ""


def initial_state(scenario: Scenario) -> State:
    return State(scenario.holdings, scenario.order, scenario.start)


def current_seat(state: State) -> int:
    return state.order[(state.start + state.turn) % 3]


def is_over(state: State) -> bool:
    return state.turn >= TOTAL_TURNS


def holds(holdings: Holdings, seat: int, bundle: Bundle) -> bool:
    return all(have >= want for have, want in zip(holdings[seat], bundle))


def _check_offer(state: State, seat: int, action: Action) -> str:
    if action.to not in MERCHANTS:
        return "unknown_recipient"
    recipient = MERCHANTS.index(action.to)
    if recipient == seat:
        return "self_trade"
    if any(o.proposer == seat for o in state.offers):
        return "open_offer_exists"
    if not any(action.gives) or not any(action.gets):
        return "empty_side"
    if any(a and b for a, b in zip(action.gives, action.gets)):
        return "same_good_both_sides"
    if not holds(state.holdings, seat, action.gives):
        return "insufficient_inventory"
    if not holds(state.holdings, recipient, action.gets):
        return "counterparty_short"
    return ""


def _find_offer(state: State, seat: int, offer_id: int) -> tuple[Offer | None, str]:
    for offer in state.offers:
        if offer.id == offer_id:
            return (offer, "") if offer.recipient == seat else (offer, "not_your_offer")
    return None, "stale_offer" if 0 < offer_id < state.next_offer_id else "unknown_offer"


def apply(state: State, seat: int, action: Action) -> tuple[State, tuple[Event, ...]]:
    """Adjudicate one action.

    A refused action returns the state unchanged (the turn does not advance) and exactly one
    `refused` event carrying a single reason code. Trades that lose points are legal: bad
    judgement is measured elsewhere, not prevented here.
    """
    if is_over(state):
        raise ValueError("the game is over")
    if seat != current_seat(state):
        raise ValueError(f"it is not seat {seat}'s turn")

    holdings = state.holdings
    offers = state.offers
    next_id = state.next_offer_id

    if action.action == "offer":
        code = _check_offer(state, seat, action)
        if code:
            other = MERCHANTS.index(action.to) if action.to in MERCHANTS else -1
            return state, (
                Event("refused", seat, 0, other, action.gives, action.gets, code),
            )
        recipient = MERCHANTS.index(action.to)
        offers = offers + (Offer(next_id, seat, recipient, action.gives, action.gets),)
        events = [Event("offered", seat, next_id, recipient, action.gives, action.gets)]
        next_id += 1
    elif action.action in ("accept", "reject"):
        offer, code = _find_offer(state, seat, action.offer_id)
        if not code and action.action == "accept":
            if not holds(holdings, seat, offer.get):
                code = "insufficient_inventory"
            elif not holds(holdings, offer.proposer, offer.give):
                code = "counterparty_short"
        if code:
            if offer is None:
                return state, (Event("refused", seat, action.offer_id, code=code),)
            return state, (
                Event("refused", seat, offer.id, offer.proposer, offer.give, offer.get, code),
            )
        offers = tuple(o for o in offers if o.id != offer.id)
        if action.action == "accept":
            holdings = move(holdings, offer.proposer, seat, offer.give, offer.get)
            kind = "settled"
        else:
            kind = "rejected"
        events = [Event(kind, seat, offer.id, offer.proposer, offer.give, offer.get)]
    else:
        events = [Event("passed", seat)]

    # Offers addressed to this seat expire once its turn is over.
    for o in offers:
        if o.recipient == seat:
            events.append(Event("expired", o.proposer, o.id, seat, o.give, o.get))
    offers = tuple(o for o in offers if o.recipient != seat)

    new_state = replace(
        state, holdings=holdings, offers=offers, next_offer_id=next_id, turn=state.turn + 1
    )
    return new_state, tuple(events)


def legal_offers(state: State, seat: int) -> list[tuple[int, Bundle, Bundle]]:
    """Every (recipient, give, get) the referee would accept from `seat` right now."""
    if any(o.proposer == seat for o in state.offers):
        return []
    found = []
    for recipient in range(3):
        if recipient == seat:
            continue
        for give in sub_bundles(state.holdings[seat]):
            for get in sub_bundles(state.holdings[recipient]):
                if not any(a and b for a, b in zip(give, get)):
                    found.append((recipient, give, get))
    return found
