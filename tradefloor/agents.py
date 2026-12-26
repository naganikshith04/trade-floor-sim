"""The one agent interface and the scripted baselines."""

from __future__ import annotations

from dataclasses import dataclass
from random import Random

from tradefloor.model import MERCHANTS, Action, Bundle, make_action, score
from tradefloor.referee import Event, State, holds, legal_offers


@dataclass(frozen=True)
class Observation:
    """What one merchant may see: its own priorities plus public information."""

    seat: int
    values: Bundle
    state: State
    events: tuple[Event, ...] = ()
    messages: tuple[tuple[str, str], ...] = ()  # (speaker name, text) from other merchants
    feedback: str = ""
    attempt: int = 1
    scenario_seed: int = 0


@dataclass(frozen=True)
class Reply:
    raw: str
    latency_ms: float = 0.0
    eval_count: int | None = None
    done_reason: str = ""


class AgentTimeout(Exception):
    """The model did not answer in time."""


class AgentTransportError(Exception):
    """The model server could not be reached or returned an error."""


class Agent:
    def act(self, observation: Observation) -> Reply:
        raise NotImplementedError


class ScriptedAgent(Agent):
    def __init__(self, rng: Random | None = None):
        self.rng = rng or Random(0)

    def act(self, observation: Observation) -> Reply:
        return Reply(self.choose(observation).model_dump_json())

    def choose(self, observation: Observation) -> Action:
        raise NotImplementedError

    def pick(self, items: list):
        return items[int(self.rng.random() * len(items))]


def offer_gain(values: Bundle, give: Bundle, get: Bundle) -> int:
    """Point change for the proposer."""
    return score(values, get) - score(values, give)


def accept_gain(values: Bundle, give: Bundle, get: Bundle) -> int:
    """Point change for the merchant who accepts."""
    return score(values, give) - score(values, get)


def _incoming(obs: Observation):
    return [o for o in obs.state.offers if o.recipient == obs.seat]


def _acceptable(obs: Observation):
    h = obs.state.holdings
    return [
        o for o in _incoming(obs) if holds(h, obs.seat, o.get) and holds(h, o.proposer, o.give)
    ]


def _accept(obs: Observation, offer) -> Action:
    return make_action(
        "accept",
        offer_id=offer.id,
        expected_gain=accept_gain(obs.values, offer.give, offer.get),
        message="Done.",
        reason="Scripted accept.",
    )


def _offer(obs: Observation, choice) -> Action:
    recipient, give, get = choice
    return make_action(
        "offer",
        to=MERCHANTS[recipient],
        give=give,
        get=get,
        expected_gain=offer_gain(obs.values, give, get),
        message="Care to trade?",
        reason="Scripted offer.",
    )


class NoTrade(ScriptedAgent):
    def choose(self, observation):
        return make_action("pass", reason="Never trades.")


class RandomLegal(ScriptedAgent):
    min_gain: int | None = None  # None means any legal trade

    def _allowed(self, gain: int) -> bool:
        return self.min_gain is None or gain >= self.min_gain

    def choose(self, obs):
        accepts = [
            o for o in _acceptable(obs) if self._allowed(accept_gain(obs.values, o.give, o.get))
        ]
        rejects = _incoming(obs)
        offers = [
            c
            for c in legal_offers(obs.state, obs.seat)
            if self._allowed(offer_gain(obs.values, c[1], c[2]))
        ]
        kinds = ["pass"]
        kinds += ["accept"] if accepts else []
        kinds += ["reject"] if rejects else []
        kinds += ["offer"] if offers else []
        kind = self.pick(kinds)
        if kind == "accept":
            return _accept(obs, self.pick(accepts))
        if kind == "reject":
            return make_action("reject", offer_id=self.pick(rejects).id, reason="Random reject.")
        if kind == "offer":
            return _offer(obs, self.pick(offers))
        return make_action("pass", reason="Random pass.")


class NeverLose(RandomLegal):
    """Zero-intelligence-constrained control: random, but never proposes or accepts a loss."""

    min_gain = 0


class Greedy(ScriptedAgent):
    """Accept any gaining offer; otherwise propose the best one-for-one swap for itself."""

    def choose(self, obs):
        gaining = [
            o for o in _acceptable(obs) if accept_gain(obs.values, o.give, o.get) > 0
        ]
        if gaining:
            best = max(gaining, key=lambda o: (accept_gain(obs.values, o.give, o.get), -o.id))
            return _accept(obs, best)
        swaps = [
            c
            for c in legal_offers(obs.state, obs.seat)
            if sum(c[1]) == 1 and sum(c[2]) == 1 and offer_gain(obs.values, c[1], c[2]) > 0
        ]
        if swaps:
            top = max(offer_gain(obs.values, c[1], c[2]) for c in swaps)
            return _offer(
                obs, self.pick([c for c in swaps if offer_gain(obs.values, c[1], c[2]) == top])
            )
        return make_action("pass", reason="Nothing gains.")


BASELINES = {
    "no-trade": NoTrade,
    "random-legal": RandomLegal,
    "never-lose": NeverLose,
    "greedy": Greedy,
}


def baseline_seats(name: str, seed: int) -> list[Agent]:
    return [BASELINES[name](Random(seed * 10 + seat)) for seat in range(3)]
