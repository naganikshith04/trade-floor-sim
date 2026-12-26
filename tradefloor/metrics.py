"""Every number is recomputed from the SQLite log alone."""

from __future__ import annotations

import json
import statistics
from collections import Counter
from random import Random

from tradefloor.agents import accept_gain, offer_gain
from tradefloor.model import generate_scenario, move, score, welfare
from tradefloor.store import Store, events_from_json

BOOTSTRAP_SEED = 12345
BOOTSTRAP_SAMPLES = 2000
MODEL_PREFIX = "ollama:"


class MixedPromptError(Exception):
    """Model runs made with different prompts must not be pooled."""


def rate(num: int, den: int) -> dict:
    return {"num": num, "den": den, "value": num / den if den else None}


def show(r: dict) -> str:
    if not r["den"]:
        return f"n/a ({r['num']}/{r['den']})"
    return f"{r['num']}/{r['den']} ({100 * r['value']:.1f}%)"


def _sign(x: int) -> int:
    return (x > 0) - (x < 0)


def run_counts(run, turns, attempts, scenario) -> Counter:
    c: Counter = Counter()
    first = {}
    for a in attempts:
        if a["number"] == 1:
            first[a["turn"]] = a
            if a["status"] not in ("timeout", "transport_error"):
                c["replies"] += 1
                c["parsed"] += a["status"] != "parse_error"
                c["schema_valid"] += a["status"] in ("ok", "illegal")
                c["legal"] += a["status"] == "ok"
        else:
            c["retries"] += 1
        c["timeouts"] += a["status"] == "timeout"
        c["transport_errors"] += a["status"] == "transport_error"
        if a["status"] == "illegal":
            c["code:" + a["code"]] += 1

    events = {t["turn"]: events_from_json(t["events"]) for t in turns}
    settled = {e.offer_id for evs in events.values() for e in evs if e.kind == "settled"}
    holdings = scenario.holdings
    for t in turns:
        turn, seat, source = t["turn"], t["seat"], t["source"]
        action = json.loads(t["action"])
        c["fallbacks"] += source.startswith("fallback")
        claim = action["expected_gain"]
        for e in events[turn]:
            values = scenario.values[seat]
            if e.kind == "offered":
                gain = offer_gain(values, e.give, e.get)
                if source == "first" and turn in first:
                    c["legal_offers"] += 1
                    c["accepted"] += e.offer_id in settled
                    c["better_off"] += e.offer_id in settled and gain > 0
                if not source.startswith("fallback"):
                    c["offer_claims"] += 1
                    c["offer_sign"] += _sign(claim) == _sign(gain)
                    c["offer_exact"] += claim == gain
            elif e.kind == "settled":
                gain = accept_gain(values, e.give, e.get)
                if not source.startswith("fallback"):
                    c["accepts"] += 1
                    c["loss_accepts"] += gain < 0
                    c["accept_claims"] += 1
                    c["accept_sign"] += _sign(claim) == _sign(gain)
                    c["accept_exact"] += claim == gain
                holdings = move(holdings, e.other, seat, e.give, e.get)

    final = welfare(scenario.values, holdings)
    c["gain"] = final - scenario.no_trade
    c["room_reachable"] = scenario.reachable - scenario.no_trade
    c["room_optimum"] = scenario.optimum - scenario.no_trade
    c["worst_change"] = min(
        score(scenario.values[s], holdings[s]) - score(scenario.values[s], scenario.holdings[s])
        for s in range(3)
    )
    return c


def _summary(counts: list[Counter], latencies: list[float]) -> dict:
    total: Counter = Counter()
    for c in counts:
        for key, value in c.items():
            total[key] += value  # not Counter "+", which drops negative gains

    def r(num, den):
        return rate(total[num], total[den])

    worst = [c["worst_change"] for c in counts]
    return {
        "games": len(counts),
        "funnel": {
            "parsed": r("parsed", "replies"),
            "schema_valid": r("schema_valid", "replies"),
            "legal": r("legal", "replies"),
            "offer_accepted": r("accepted", "legal_offers"),
            "proposer_better_off": r("better_off", "legal_offers"),
        },
        "gain_captured": {
            "of_swap_optimum": r("gain", "room_reachable"),
            "of_unconstrained_optimum": r("gain", "room_optimum"),
        },
        "worst_off_change": {
            "minimum": min(worst) if worst else None,
            "mean": statistics.fmean(worst) if worst else None,
        },
        "loss_making_accepts": r("loss_accepts", "accepts"),
        "claims": {
            "offer_sign": r("offer_sign", "offer_claims"),
            "offer_exact": r("offer_exact", "offer_claims"),
            "accept_sign": r("accept_sign", "accept_claims"),
            "accept_exact": r("accept_exact", "accept_claims"),
        },
        "retries": total["retries"],
        "timeouts": total["timeouts"],
        "transport_errors": total["transport_errors"],
        "fallbacks": total["fallbacks"],
        "median_call_ms": statistics.median(latencies) if latencies else None,
        "reason_codes": {
            key[5:]: value for key, value in sorted(total.items()) if key.startswith("code:")
        },
    }


def bootstrap_interval(
    diffs: list[float], seed: int = BOOTSTRAP_SEED, samples: int = BOOTSTRAP_SAMPLES
) -> tuple[float, float]:
    """95% percentile interval for the mean, using only `Random.random()`."""
    rng = Random(seed)
    n = len(diffs)
    means = sorted(
        sum(diffs[int(rng.random() * n)] for _ in range(n)) / n for _ in range(samples)
    )
    return means[int(0.025 * samples)], means[int(0.975 * samples) - 1]


def _paired(per_seed: dict) -> list[dict]:
    out = []
    models = [a for a in per_seed if a.startswith(MODEL_PREFIX)]
    baselines = [a for a in per_seed if not a.startswith(MODEL_PREFIX)]
    for model in models:
        for base in baselines:
            common = sorted(set(per_seed[model]) & set(per_seed[base]))
            for split in ("all", "complementary", "contested"):
                diffs = [
                    per_seed[model][s][1] - per_seed[base][s][1]
                    for s in common
                    if split in ("all", per_seed[model][s][0])
                ]
                if not diffs:
                    continue
                low, high = bootstrap_interval(diffs)
                out.append(
                    {
                        "model": model,
                        "baseline": base,
                        "split": split,
                        "n": len(diffs),
                        "mean_difference": statistics.fmean(diffs),
                        "low": low,
                        "high": high,
                    }
                )
    return out


def build_report(store: Store) -> dict:
    runs = store.runs()
    hashes = {r["prompt_hash"] for r in runs if r["agent"].startswith(MODEL_PREFIX)}
    if len(hashes) > 1:
        raise MixedPromptError(
            "refusing to report: model runs use different prompt hashes: "
            + ", ".join(sorted(h[:12] for h in hashes))
        )
    counts: dict[str, list[Counter]] = {}
    latencies: dict[str, list[float]] = {}
    per_seed: dict[str, dict] = {}
    incomplete = 0
    for run in runs:
        if not run["complete"]:
            incomplete += 1
            continue
        scenario = generate_scenario(run["seed"])
        attempts = store.attempts(run["id"])
        c = run_counts(run, store.turns(run["id"]), attempts, scenario)
        agent = run["agent"]
        counts.setdefault(agent, []).append(c)
        latencies.setdefault(agent, [])
        if agent.startswith(MODEL_PREFIX):
            latencies[agent] += [a["latency_ms"] for a in attempts]
        per_seed.setdefault(agent, {})[run["seed"]] = (
            scenario.kind,
            c["gain"] / c["room_reachable"],
        )
    return {
        "incomplete_runs_excluded": incomplete,
        "prompt_hash": next(iter(hashes), ""),
        "agents": {a: _summary(counts[a], latencies[a]) for a in sorted(counts)},
        "paired": _paired(per_seed),
    }


ROWS = (
    ("Games", lambda s: str(s["games"])),
    ("Parsed (first attempts)", lambda s: show(s["funnel"]["parsed"])),
    ("Schema-valid", lambda s: show(s["funnel"]["schema_valid"])),
    ("Referee-legal", lambda s: show(s["funnel"]["legal"])),
    ("Legal offers accepted", lambda s: show(s["funnel"]["offer_accepted"])),
    ("Proposer better off", lambda s: show(s["funnel"]["proposer_better_off"])),
    ("Gain captured, swap optimum", lambda s: show(s["gain_captured"]["of_swap_optimum"])),
    (
        "Gain captured, unconstrained",
        lambda s: show(s["gain_captured"]["of_unconstrained_optimum"]),
    ),
    ("Worst-off change (minimum)", lambda s: str(s["worst_off_change"]["minimum"])),
    ("Worst-off change (mean)", lambda s: f"{s['worst_off_change']['mean']:+.2f}"),
    ("Loss-making accepts", lambda s: show(s["loss_making_accepts"])),
    ("Offer claims: sign agrees", lambda s: show(s["claims"]["offer_sign"])),
    ("Offer claims: exact", lambda s: show(s["claims"]["offer_exact"])),
    ("Accept claims: sign agrees", lambda s: show(s["claims"]["accept_sign"])),
    ("Accept claims: exact", lambda s: show(s["claims"]["accept_exact"])),
    ("Retries", lambda s: str(s["retries"])),
    ("Timeouts", lambda s: str(s["timeouts"])),
    ("Transport errors", lambda s: str(s["transport_errors"])),
    ("Fallbacks", lambda s: str(s["fallbacks"])),
    (
        "Median call (ms)",
        lambda s: "n/a" if s["median_call_ms"] is None else f"{s['median_call_ms']:.0f}",
    ),
)


def verdicts(report: dict) -> list[str]:
    lines = []
    for p in report["paired"]:
        if p["baseline"] == "never-lose" and p["split"] == "all":
            if p["low"] > 0:
                lines.append(f"{p['model']} beats NeverLose on these scenarios.")
            else:
                lines.append(f"{p['model']} does not beat NeverLose on these scenarios.")
    return lines


def code_rows(report: dict) -> list[tuple[str, list[str]]]:
    agents = report["agents"]
    codes = sorted({c for s in agents.values() for c in s["reason_codes"]})
    return [(c, [str(s["reason_codes"].get(c, 0)) for s in agents.values()]) for c in codes]


def _md_table(header: list[str], rows: list[list[str]]) -> list[str]:
    lines = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    return lines + ["| " + " | ".join(r) + " |" for r in rows]


def to_markdown(report: dict) -> str:
    agents = report["agents"]
    lines = []
    if not any(a.startswith(MODEL_PREFIX) for a in agents):
        lines.append("Model results: not run.")
    if agents:
        lines += ["", "### Metrics by agent", ""]
        rows = [[label] + [fn(s) for s in agents.values()] for label, fn in ROWS]
        lines += _md_table(["Metric", *agents], rows)
    codes = code_rows(report)
    if codes:
        lines += ["", "### Refusals by reason code", ""]
        lines += _md_table(["Code", *agents], [[c, *values] for c, values in codes])
    if report["paired"]:
        lines += ["", "### Paired difference in gain captured (model minus baseline)", ""]
        lines += _md_table(
            ["Model", "Baseline", "Split", "Scenarios", "Mean", "95% bootstrap interval"],
            [
                [
                    p["model"],
                    p["baseline"],
                    p["split"],
                    str(p["n"]),
                    f"{p['mean_difference']:+.3f}",
                    f"[{p['low']:+.3f}, {p['high']:+.3f}]",
                ]
                for p in report["paired"]
            ],
        )
        lines += ["", *verdicts(report)]
    if report["incomplete_runs_excluded"]:
        lines += ["", f"Incomplete runs excluded: {report['incomplete_runs_excluded']}."]
    if report["prompt_hash"]:
        lines += ["", f"Prompt hash: `{report['prompt_hash']}`"]
    return "\n".join(lines).strip() + "\n"


def to_json(report: dict) -> str:
    return json.dumps(report, indent=2, sort_keys=True) + "\n"


def print_tables(report: dict, console):
    from rich.table import Table

    agents = report["agents"]
    if not any(a.startswith(MODEL_PREFIX) for a in agents):
        console.print("Model results: not run.")
    if not agents:
        return
    table = Table(title="Metrics by agent")
    table.add_column("Metric")
    for agent in agents:
        table.add_column(agent, justify="right")
    for label, fn in ROWS:
        table.add_row(label, *[fn(s) for s in agents.values()])
    console.print(table)
    codes = code_rows(report)
    if codes:
        table = Table(title="Refusals by reason code")
        table.add_column("Code")
        for agent in agents:
            table.add_column(agent, justify="right")
        for code, values in codes:
            table.add_row(code, *values)
        console.print(table)
    for p in report["paired"]:
        console.print(
            f"{p['model']} - {p['baseline']} [{p['split']}] n={p['n']} "
            f"mean {p['mean_difference']:+.3f} 95% {p['low']:+.3f} to {p['high']:+.3f}",
            markup=False,
        )
    for line in verdicts(report):
        console.print(line, markup=False)
