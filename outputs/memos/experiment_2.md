# Decision memo: routine retrain (logistic_refresh) vs logistic

**Recommendation: NO-SHIP**

- no significant difference (CUPED p = 0.757)

*This is a simulated experiment on synthetic data.*

## Hypothesis
Retraining the production model with stronger regularisation changes per-user CTR.

Control: `logistic`. Treatment: `logistic_refresh`.

## Design
- Unit of randomisation and analysis: user, 5 impressions each.
- Primary metric: per-user CTR.
- Baseline from pilot: mean 0.2969, SD 0.2702.
- Minimum detectable effect: 5% relative.
- Required: 5,201 users per arm (alpha 0.05, power 80%).
- Enrolled: 5,289 control, 5,322 treatment.
- Sample ratio mismatch: p = 0.749 (PASS).

## Primary metric
Control CTR 0.2987, treatment CTR 0.2945.

| Analysis | Difference | Welch 95% CI | Bootstrap 95% CI | Relative lift [95% CI] | p-value |
|---|---|---|---|---|---|
| Unadjusted | -0.0043 | [-0.0147, +0.0062] | [-0.0145, +0.0062] | -1.43% [-4.78%, +2.09%] | 0.423 |
| CUPED (decision) | +0.0014 | [-0.0077, +0.0106] | [-0.0079, +0.0104] | +0.48% [-2.58%, +3.55%] | 0.757 |

CUPED used theta = 1.157. The covariate correlates
0.48 with the metric, which cut variance by
23.0% and narrowed the interval by
12.2%.

## Guardrails
| Guardrail | Observed | Limit | Status |
|---|---|---|---|
| item entropy drop (%) | -0.178 | 10 | PASS |
| top item share increase | +0.002 | 0.1 | PASS |

Normalised item entropy: control 0.898, treatment
0.900. Top item share: control
15.3%, treatment
15.5%.

## Shipping rules (fixed before the test)
Ship only if all hold: no sample ratio mismatch (p >= 0.001); CUPED
difference positive with p < 0.05; entropy falls by at most
10%; top item share rises by at most
10%.

## Simulation-only check (not used for the decision)
The true lift in the simulator is -0.01%.
