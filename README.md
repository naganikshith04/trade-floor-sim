# tradefloor

**Every run is replay-verifiable and every trade is scored.**

## What it does

Three merchants (Mira, Tobin, Sefa) trade food, water and firewood in your terminal. A local
Ollama model can play them; a deterministic Python referee decides what is legal. Each game is
logged to SQLite with a hash chain, so anyone can re-adjudicate it without a model. Because the
economy is small enough to solve exactly, every game is measured against its true optima.

Built with AI assistance.

## Quickstart

Python 3.12. No Ollama is needed for these:

```bash
pip install -r requirements.txt -r requirements-dev.txt
python -m tradefloor sample --db sample.sqlite
python -m tradefloor replay 1 --db sample.sqlite
python -m tradefloor verify 1 --db sample.sqlite
python -m tradefloor report sample.sqlite
python -m pytest
```

`sample` records a scripted game on your machine (seed 1, Greedy merchants). It is a demo of the
tooling, not a model result.

With a local model (Ollama 0.31.2 or later):

```bash
ollama pull qwen3.5:9b
python -m tradefloor play --seed 1
```

Options: `--no-anim`, `--speed 2`, `--ascii`, and the `NO_COLOR` variable. Output that is not a
terminal is printed plainly, one frame per turn. `replay 1 --svg shot.svg` saves a screenshot.
Settings are environment variables; see `.env.example`.

## Rules

- 3 units of each good exist. Each merchant privately values one good at 5 points per unit, one at
  4 and one at 3. Holdings are public.
- Seed decides priorities, starting holdings, speaking order and starting seat. Scenarios with no
  mutually beneficial swap are redrawn.
- 6 rounds (18 turns). A turn is `offer`, `accept`, `reject` or `pass`.
- An open offer expires after its recipient's next turn.
- Losing trades are legal: bad judgement is measured, not prevented.
- A failed reply is retried once with the reason. After a second failure, `play` uses a labelled
  Greedy stand-in; `eval` passes, so scripted play never adds to a model's score.

### Reason codes

| Code | Meaning |
|---|---|
| `insufficient_inventory` | you do not hold what you would hand over |
| `counterparty_short` | the other merchant does not hold what they would hand over |
| `self_trade` | the offer is addressed to yourself |
| `empty_side` | one side of the offer is empty |
| `same_good_both_sides` | a good appears on both sides |
| `unknown_recipient` | no merchant has that name |
| `stale_offer` | the offer was already settled, declined or expired |
| `unknown_offer` | that offer number never existed |
| `not_your_offer` | the offer is addressed to someone else |
| `open_offer_exists` | you already have an open offer (a defensive check: normal turn order expires it first) |

## Architecture

```
model    goods, seeded scenarios, exact optima, strict action schema
referee  pure apply(state, seat, action) -> (state, events)
agents   one act(observation) interface; NoTrade, RandomLegal, NeverLose, Greedy
ollama_agent  local-only model merchant and preflight checks
game     turn loop: adjudicate, retry, fall back
store    SQLite log, hash chain, verify
metrics  funnel, gain captured, claim audit, bootstrap
ui       Abacus Floor renderer, fed by referee events
```

`verify` rebuilds the scenario from the seed, re-parses and re-adjudicates every recorded reply,
compares hashes and names the first turn that differs. Exit codes: 0 verified, 1 diverged,
2 incomplete. **What it proves:** the referee's outcomes follow from the recorded replies. It does
not prove a model would generate those replies again, and it is not tamper-proof against someone
who rewrites the whole chain.

## Beyond the original

The idea started from [Token Defenders](https://github.com/chr1zz/token-defenders-cli), where LLMs
play a survivor-like and explain every pick, with replays. Credit to it for the reason-and-replay
idea. This project is a different game (a negotiation economy) and adds:

- a claim audit: the model's stated gain next to the referee's exact figure;
- verification that needs no model and names the first divergent turn;
- outcomes measured against exact optima and scripted controls, including a random trader that
  never accepts a loss;
- refusals explained by reason code across a funnel, not a single JSON-valid percentage.

Agora already covers larger local-model trading economies; this project stays small so that it
can be solved exactly.

## Evaluation

Method and definitions are in [`eval/METRICS.md`](eval/METRICS.md). Develop on
`eval/dev_seeds.txt`; report on the 30 seeds in `eval/heldout_seeds.txt`.

```bash
python -m tradefloor eval --model qwen3.5:9b --seeds eval/heldout_seeds.txt --db eval/results.sqlite --freeze eval/prompt.lock
python -m tradefloor report eval/results.sqlite --out eval/REPORT.md --update-readme README.md
```

The runner is resumable and also plays all four baselines. After it finishes, run `verify` on each
run, and commit the database, report, `prompt.lock` and a hardware note.

### Results

Results are added after the first real run.

<!-- results:start -->
Model results: not run.
<!-- results:end -->

### External check of the scoring arithmetic

[CaSiNo](https://github.com/kushalchawla/CaSiNo) (Chawla et al., NAACL 2021, CC BY 4.0) uses the
same 5/4/3 points.

```bash
python scripts/fetch_casino.py --commit <40-character commit id>
python -m tradefloor casino-check data/casino.json
```

The script records the commit and SHA-256 in `data/casino.lock.json`; commit that file. This check
has not been run yet, and the loader was written from the published format, not inspected against
the downloaded file. The test fixture `tests/fixtures/casino_synthetic.json` is **synthetic**, not
an excerpt of CaSiNo. The check covers point arithmetic only, not the referee or any model.

## Limitations

- Toy economy with linear values and three goods.
- A 30-scenario sample is small.
- One model plays all three seats, so it negotiates with itself.
- Constrained output inflates parse and schema rates.
- Live model runs are not reproducible; only their adjudication is.
- A stated reason is not evidence of how the model reasoned.
- Any result applies only to the tested model tags and hardware.
- Not yet done: a real model game, the held-out evaluation, the CaSiNo run, a committed sample
  database or screenshot, and a by-eye check of the animation in Windows Terminal.

## License

MIT
