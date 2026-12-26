# Metric definitions (fixed before the held-out run)

All metrics are computed from the SQLite log. Every rate is printed as numerator/denominator;
an empty denominator prints `n/a`.

| Metric | Numerator | Denominator |
|---|---|---|
| Parsed | first attempts that are valid JSON | first attempts that returned a reply |
| Schema-valid | first attempts matching the strict schema | same |
| Referee-legal | first attempts the referee allows | same |
| Legal offers accepted | those offers later settled | legal offers made on a first attempt |
| Proposer better off | settled and the proposer gained points | same |
| Gain captured | final welfare minus no-trade welfare, summed over games | optimum minus no-trade, summed; once for the swap optimum, once unconstrained |
| Loss-making accepts | accepts that lowered the accepter's points | all accepts (fallback turns excluded) |
| Claim sign / exact | `expected_gain` agrees in sign / exactly with the referee's figure | offers, and separately accepts (fallback turns excluded) |

Timeouts, transport errors, retries, fallbacks and refusal reason codes are counted separately.
The worst-off change is each game's smallest per-merchant point change.

**Comparison.** For each scenario, the model's share of the swap-optimum gain minus each
baseline's share. The mean difference has a 95% percentile bootstrap interval (2,000 resamples,
seed 12345), for all scenarios and split into complementary (three different favourite goods) and
contested. The model "beats NeverLose" only if the lower bound of the all-scenario interval is
above zero.

**Run size.** 30 held-out seeds. Time one full game first. If 30 is not feasible, record the
reduced number and the reason here before looking at any result.
