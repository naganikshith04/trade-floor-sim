"""Resumable evaluation: the model and every baseline on the same seeds."""

from __future__ import annotations

from pathlib import Path

from tradefloor.agents import BASELINES, baseline_seats
from tradefloor.metrics import MODEL_PREFIX, MixedPromptError
from tradefloor.model import generate_scenario
from tradefloor.store import Store, record_game


def load_seeds(path) -> list[int]:
    seeds = []
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        text = line.split("#")[0].strip()
        if text:
            seeds.append(int(text))
    if not seeds or len(set(seeds)) != len(seeds):
        raise ValueError(f"{path} must list distinct integer seeds, one per line")
    return seeds


def freeze_prompt(path, digest: str):
    """Write the prompt hash on first use; afterwards refuse any other hash."""
    target = Path(path)
    if not target.exists():
        target.write_text(digest + "\n", encoding="utf-8")
    elif target.read_text(encoding="utf-8").strip() != digest:
        raise MixedPromptError(f"prompt hash differs from the frozen one in {path}")


def run_eval(store: Store, seeds, model_label=None, model_agents=None, meta=None, log=print) -> int:
    """Play every missing (agent, seed) game. Returns the number of games played."""
    jobs = [(name, None) for name in BASELINES]
    if model_label:
        if not model_label.startswith(MODEL_PREFIX):
            raise ValueError("model labels start with " + MODEL_PREFIX)
        for row in store.runs():
            if row["agent"].startswith(MODEL_PREFIX) and row["prompt_hash"] != meta["prompt_hash"]:
                raise MixedPromptError("this database holds runs made with a different prompt")
        jobs.append((model_label, meta))
    played = 0
    for seed in seeds:
        for agent, extra in jobs:
            existing = [r for r in store.runs() if r["agent"] == agent and r["seed"] == seed]
            if any(r["complete"] for r in existing):
                continue
            for row in existing:
                store.delete_run(row["id"])  # half-played game from an interrupted session
            agents = model_agents() if extra is not None else baseline_seats(agent, seed)
            record_game(store, generate_scenario(seed), agents, "eval", agent, **(extra or {}))
            played += 1
            log(f"seed {seed}: {agent} done")
    return played
