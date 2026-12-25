# Ad Recommendation Policy Evaluation: Offline Evaluation and A/B Testing on Synthetic Data

**Business question:** a team serves one ad per page view using a logistic regression CTR model. A gradient-boosted model is proposed as a replacement. Can we tell from old logs whether it is better, confirm it with a controlled experiment, and make a defensible ship or no-ship call?

This project answers that end to end: simulate the ad system, train five policies, evaluate them off-policy, check those estimates against a known ground truth, A/B test the winner, write the decision memo, and serve the result behind an API and dashboard.

> **The data is synthetic and the online A/B test is a simulation.** This is deliberate: because the true click probabilities are known, every statistical method here can be checked rather than trusted. The numbers say nothing about any real ad system.

## Results

| Question | Answer |
|---|---|
| Should the GBM replace logistic regression? | **Ship.** CTR lift **+8.7%** (95% CI +5.4% to +12.0%, CUPED, p < 0.001). True lift in the simulator: +7.6% |
| Should a routine retrain of the logistic model ship? | **No.** +0.5% (95% CI -2.6% to +3.6%, p = 0.76). True lift: -0.01% |
| Did offline evaluation pick the right policy? | Yes, on both logs. Full ranking correct on the random log (Spearman 1.0), one swap between near-tied policies on the biased log (0.9) |
| Which estimator was most accurate? | Doubly Robust with weights clipped at 50 |
| Is the test calibrated? | A/A false-positive rate **4.6%** over 2,000 tests (target 5%) |
| What does peeking cost? | 10 naive looks: **20.0%** false positives. Pocock: 5.3%. O'Brien-Fleming: 5.1% |
| What did CUPED buy? | **24% less variance**, 13% narrower confidence interval |

Full run: about 3.5 minutes on a single CPU core. Seed 42.

### Policies against ground truth

| Policy | True CTR | Offline estimate, random log (95% CI) |
|---|---|---|
| GBM | **0.315** | 0.311 (0.301 to 0.321) |
| Logistic regression (production) | 0.294 | 0.289 (0.278 to 0.299) |
| LinUCB | 0.291 | 0.281 (0.271 to 0.293) |
| Popularity | 0.192 | 0.192 (0.182 to 0.201) |
| Random | 0.127 | 0.124 (0.122 to 0.126) |

![Estimated against true policy value](outputs/figures/estimated_vs_true.png)

### What the estimator study showed

200 fresh logs per sample size (1k, 5k, 20k, 50k) and logging policy.

![Estimator error against sample size](outputs/figures/estimator_error.png)

- **The Direct Method is confidently wrong.** Its reward model is misspecified, so bias stays near -0.035 however much data arrives. Its intervals are very narrow and almost never contain the truth.
- **DR beats IPW on variance.** Both are essentially unbiased without clipping, but at 50k impressions DR's RMSE is about 18% lower on both logs. It uses the same imperfect reward model, then corrects it with observed clicks.
- **Clipping is a bias-variance trade.** On the biased log at 1k impressions, clipping DR at 20 cuts RMSE from 0.062 to 0.047. At 50k the same threshold makes it worse (0.010 against 0.009), and coverage falls to 78%.
- **Aggressive clipping breaks IPW.** A threshold of 10 leaves a bias near -0.10. DR degrades far less, because the reward model covers the weight that was cut.
- **A caveat worth stating.** On the single biased evaluation log, the logistic policy's interval (0.269 to 0.290) missed its true value of 0.294. A 95% interval will sometimes miss, and clipping adds a little bias.

![Effect of clipping](outputs/figures/clipping.png)

### Experimentation

![A/A p-values and power](outputs/figures/aa_and_power.png)

- **Design:** users are the unit of randomisation and analysis (5 impressions each). Detecting a 5% relative lift needs 5,201 users per arm.
- **Power check:** simulation gives 76.8% against a design target of 80%. A proportional lift also raises the treatment arm's variance, which the equal-variance formula ignores. Accounting for it predicts about 78.5%; the rest is consistent with simulation noise.
- **Assignment:** salted SHA-256 bucketing with a chi-square sample ratio mismatch check.
- **CUPED:** the unadjusted lift in the winning test was +10.4%, the adjusted one +8.7%, against a truth of +7.6%.
- **Guardrails:** the GBM reduced item entropy by 3.6% (limit 10%) and did not concentrate traffic on one ad.

![A/B results](outputs/figures/ab_results.png)
![Peeking](outputs/figures/peeking.png)

Decision memos: [GBM against logistic](outputs/memos/experiment_1.md), [routine retrain](outputs/memos/experiment_2.md).

## Architecture

```mermaid
flowchart LR
    A[data_generator<br/>ground-truth click model] --> B[policies<br/>5 ad-serving policies]
    A --> C[offline_eval<br/>DM, IPW, SNIPW, DR]
    B --> C
    C -->|best candidate| D[experiment<br/>A/A, power, A/B, CUPED, peeking]
    A --> D
    D --> E[outputs/<br/>CSV, JSON, PNG, memos, models]
    E --> F[api.py<br/>FastAPI]
    E --> G[dashboard.py<br/>Streamlit]
```

| File | Role |
|---|---|
| `config.py` | Every constant, seeded random streams, full and quick settings |
| `data_generator.py` | Ground-truth click model, logging policies, pre-experiment covariate |
| `policies.py` | Random, Popularity, Logistic, GBM, LinUCB behind one interface |
| `offline_eval.py` | Cross-fitted off-policy estimators, bootstrap, validation study, ranking |
| `experiment.py` | Bucketing, SRM, power, A/A, sequential boundaries, CUPED, guardrails, memos |
| `run_pipeline.py` | End-to-end orchestration and command line |
| `api.py` | `GET /health`, `POST /recommend` |
| `dashboard.py` | Results explorer and interactive recommendations |

## How to run

Requires Python 3.10+.

```bash
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt

python run_pipeline.py             # full run
python run_pipeline.py --quick     # fast smoke run (overwrites outputs/)

uvicorn api:app --reload           # http://127.0.0.1:8000/docs
streamlit run dashboard.py         # http://localhost:8501
```

Run the pipeline before starting the API, since it creates the model file. To keep a quick run separate, add `--output-dir /some/folder`, and set `ADREC_OUTPUT_DIR` to the same folder for the API and dashboard.

```bash
curl -X POST http://127.0.0.1:8000/recommend \
  -H "Content-Type: application/json" \
  -d '{"context": [0.5, -1.0, 0.2, 0.0, 1.1, -0.3, 0.4, 1.5], "top_k": 3}'
```

## Method notes

**Click model.** For context `x` in 8 dimensions and ad `a` out of 20:

```
logit p(x, a) = intercept + item_bias[a] + x . interaction[a] + curvature[a] * (x0^2 - 1)
```

The last feature carries a large weight shared by all ads (user activity). The curvature term is what a logistic model with linear interactions cannot represent. **The simulator was designed so that a tree model has something to find**, so the GBM winning demonstrates the evaluation workflow, not that GBMs are generally better for CTR.

**Estimators.** With `w = pi(a|x) / p(a|x)`: DM averages the reward model under the target policy; IPW averages `w*r`; SNIPW divides `sum(w*r)` by `sum(w)`; DR adds `w*(r - q_hat)` to DM. The reward model is a per-ad ridge regression with 2-fold cross-fitting.

**Sequential testing.** Pocock and O'Brien-Fleming constants are computed by numerical integration (Armitage-McPherson recursion) and match the published values for 10 looks (2.555 and 2.087). The one approximation is treating each look's Welch statistic as normal, which is accurate at these sample sizes.

**Shipping rules (fixed in advance).** No sample ratio mismatch (p >= 0.001), a positive CUPED difference with p < 0.05, item entropy down no more than 10%, and top-ad share up no more than 10 points.

## Choices and assumptions

- Policies are trained on 120,000 uniformly random impressions. Evaluation uses separate logs of 100,000 impressions each.
- The biased logger is a softmax over noisy item popularity and ignores context.
- The candidate is chosen from the random-log estimates only. True values are never used for selection.
- "Production" is the logistic policy; every learned policy explores with epsilon = 0.10.
- "True" policy values are exact expectations over 100,000 reference contexts.
- The CUPED covariate is a 20-impression click rate under random serving, measured before assignment. Its correlation with the metric is about 0.47 to 0.49.
- Bootstrap intervals for offline estimates hold the reward model fixed.

## Limitations

- **Synthetic data.** Real logs have missing features, delayed and noisy clicks, bots and tracking errors.
- **Single slot.** One ad per impression; no slates and no position effects.
- **Stationary world.** No drift, seasonality, novelty effects or ad fatigue.
- **Independent users.** No interference, ad budgets or auction dynamics.
- **Known, correct propensities.** In production they must be logged carefully; estimated propensities add bias.
- **Generous exploration data.** Few real systems have 120,000 fully random impressions to train on, and LinUCB's replay method uses only about 5% of them.
- **One metric.** Revenue, long-term retention and advertiser fairness are not modelled.
- **Not production hardened.** The API has no authentication or monitoring. Joblib files can execute code, so load only models you built.

Results may differ slightly with other library versions.

## Resume bullet templates

- Built an off-policy evaluation framework (DM, IPW, SNIPW, DR with cross-fitting) for ad recommendation on synthetic data; validated against ground truth, with DR reducing RMSE by **[X]%** over IPW.
- Designed a user-level A/B testing pipeline (power analysis, SRM checks, CUPED, sequential boundaries) that cut metric variance by **[Y]%** and held the A/A false-positive rate at **[Z]%**.
- Shipped a simulated model upgrade with a **[L]%** CTR lift (95% CI **[lo, hi]**) through an automated decision memo, FastAPI service and Streamlit dashboard.
