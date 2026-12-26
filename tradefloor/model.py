"""The economy: goods, private priorities, seeded scenarios, exact optima and the action schema."""

from __future__ import annotations

import itertools
from dataclasses import dataclass
from random import Random
from typing import Iterator, Literal

from pydantic import BaseModel, ConfigDict, Field

MERCHANTS = ("Mira", "Tobin", "Sefa")
GOODS = ("food", "water", "firewood")
UNITS = 3
POINTS = {"High": 5, "Medium": 4, "Low": 3}  # CaSiNo's point values
ROUNDS = 6
TOTAL_TURNS = ROUNDS * len(MERCHANTS)

Bundle = tuple[int, int, int]
Holdings = tuple[Bundle, Bundle, Bundle]


class Action(BaseModel):
    """One merchant reply. Flat and strict so nothing is silently coerced."""

    model_config = ConfigDict(strict=True, extra="forbid", frozen=True)

    action: Literal["offer", "accept", "reject", "pass"]
    to: str = Field(max_length=20)
    offer_id: int = Field(ge=0)
    give_food: int = Field(ge=0)
    give_water: int = Field(ge=0)
    give_firewood: int = Field(ge=0)
    get_food: int = Field(ge=0)
    get_water: int = Field(ge=0)
    get_firewood: int = Field(ge=0)
    expected_gain: int
    message: str = Field(max_length=160)
    reason: str = Field(max_length=240)

    @property
    def gives(self) -> Bundle:
        return (self.give_food, self.give_water, self.give_firewood)

    @property
    def gets(self) -> Bundle:
        return (self.get_food, self.get_water, self.get_firewood)


def make_action(
    kind: str,
    *,
    to: str = "",
    offer_id: int = 0,
    give: Bundle = (0, 0, 0),
    get: Bundle = (0, 0, 0),
    expected_gain: int = 0,
    message: str = "",
    reason: str = "",
) -> Action:
    return Action(
        action=kind,
        to=to,
        offer_id=offer_id,
        give_food=give[0],
        give_water=give[1],
        give_firewood=give[2],
        get_food=get[0],
        get_water=get[1],
        get_firewood=get[2],
        expected_gain=expected_gain,
        message=message,
        reason=reason,
    )


def score(values: Bundle, bundle: Bundle) -> int:
    return sum(v * q for v, q in zip(values, bundle))


def welfare(values: tuple[Bundle, ...], holdings) -> int:
    return sum(score(v, h) for v, h in zip(values, holdings))


def sub_bundles(bundle) -> Iterator[Bundle]:
    """Every non-empty bundle that fits inside `bundle`."""
    for combo in itertools.product(*(range(q + 1) for q in bundle)):
        if any(combo):
            yield combo


def all_allocations() -> Iterator[Holdings]:
    """All 1,000 ways to split 3 units of each of 3 goods among 3 merchants."""
    splits = [(a, b, UNITS - a - b) for a in range(UNITS + 1) for b in range(UNITS + 1 - a)]
    for per_good in itertools.product(splits, repeat=len(GOODS)):
        yield tuple(tuple(per_good[g][seat] for g in range(3)) for seat in range(3))


def move(holdings: Holdings, giver: int, taker: int, give: Bundle, get: Bundle) -> Holdings:
    """Holdings after `giver` hands `give` to `taker` and receives `get`."""
    rows = [list(row) for row in holdings]
    for g in range(3):
        rows[giver][g] += get[g] - give[g]
        rows[taker][g] += give[g] - get[g]
    return tuple(tuple(row) for row in rows)


def unconstrained_optimum(values: tuple[Bundle, ...]) -> int:
    return max(welfare(values, allocation) for allocation in all_allocations())


def reachable_optimum(values: tuple[Bundle, ...], holdings: Holdings) -> int:
    """Best welfare over chains of bilateral swaps that strictly benefit both sides."""
    seen = {holdings}
    frontier = [holdings]
    best = welfare(values, holdings)
    while frontier:
        current = frontier.pop()
        for a, b in itertools.combinations(range(3), 2):
            for give in sub_bundles(current[a]):
                for get in sub_bundles(current[b]):
                    if any(x and y for x, y in zip(give, get)):
                        continue
                    if score(values[a], get) <= score(values[a], give):
                        continue
                    if score(values[b], give) <= score(values[b], get):
                        continue
                    following = move(current, a, b, give, get)
                    if following not in seen:
                        seen.add(following)
                        frontier.append(following)
                        best = max(best, welfare(values, following))
    return best


def shuffle(items: list, rng: Random) -> list:
    """Fisher-Yates using only `rng.random()`, so results are stable across Python versions."""
    out = list(items)
    for i in range(len(out) - 1, 0, -1):
        j = int(rng.random() * (i + 1))
        out[i], out[j] = out[j], out[i]
    return out


@dataclass(frozen=True)
class Scenario:
    seed: int
    values: tuple[Bundle, Bundle, Bundle]  # private points per unit, by seat
    holdings: Holdings
    order: tuple[int, int, int]
    start: int
    no_trade: int
    reachable: int
    optimum: int
    kind: str  # "complementary" or "contested"


def generate_scenario(seed: int) -> Scenario:
    rng = Random(seed)
    while True:
        values = tuple(tuple(shuffle(list(POINTS.values()), rng)) for _ in MERCHANTS)
        units = shuffle([g for g in range(3) for _ in range(UNITS)], rng)
        holdings = tuple(
            tuple(units[seat * 3 : seat * 3 + 3].count(g) for g in range(3)) for seat in range(3)
        )
        order = tuple(shuffle([0, 1, 2], rng))
        start = int(rng.random() * 3)
        no_trade = welfare(values, holdings)
        reachable = reachable_optimum(values, holdings)
        if reachable <= no_trade:
            continue  # no voluntary gain available: redraw
        favourites = {v.index(POINTS["High"]) for v in values}
        kind = "complementary" if len(favourites) == 3 else "contested"
        return Scenario(
            seed,
            values,
            holdings,
            order,
            start,
            no_trade,
            reachable,
            unconstrained_optimum(values),
            kind,
        )
