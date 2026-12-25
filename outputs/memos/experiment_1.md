# Decision memo: gbm vs logistic

**Recommendation: SHIP**

- significant CTR gain, split healthy, all guardrails passed

*This is a simulated experiment on synthetic data.*

## Hypothesis
Serving ads with the gbm policy raises per-user CTR over the production logistic policy without reducing ad diversity.

Control: `logistic`. Treatment: `gbm`.

## Design
- Unit of randomisation and analysis: user, 5 impressions each.
- Primary metric: per-user CTR.
- Baseline from pilot: mean 0.2969, SD 0.2702.
- Minimum detectable effect: 5% relative.
- Required: 5,201 users per arm (alpha 0.05, power 80%).
- Enrolled: 5,383 control, 5,228 treatment.
- Sample ratio mismatch: p = 0.132 (PASS).

## Primary metric
Control CTR 0.2969, treatment CTR 0.3278.

| Analysis | Difference | Welch 95% CI | Bootstrap 95% CI | Relative lift [95% CI] | p-value |
|---|---|---|---|---|---|
| Unadjusted | +0.0309 | [+0.0203, +0.0415] | [+0.0201, +0.0413] | +10.41% [+6.71%, +14.22%] | 1.03e-08 |
| CUPED (decision) | +0.0257 | [+0.0165, +0.0349] | [+0.0162, +0.0352] | +8.66% [+5.37%, +12.02%] | 4.75e-08 |

CUPED used theta = 1.192. The covariate correlates
0.49 with the metric, which cut variance by
23.9% and narrowed the interval by
12.8%.

## Guardrails
| Guardrail | Observed | Limit | Status |
|---|---|---|---|
| item entropy drop (%) | +3.625 | 10 | PASS |
| top item share increase | -0.017 | 0.1 | PASS |

Normalised item entropy: control 0.897, treatment
0.864. Top item share: control
15.8%, treatment
14.1%.

## Shipping rules (fixed before the test)
Ship only if all hold: no sample ratio mismatch (p >= 0.001); CUPED
difference positive with p < 0.05; entropy falls by at most
10%; top item share rises by at most
10%.

## Simulation-only check (not used for the decision)
The true lift in the simulator is +7.57%.
