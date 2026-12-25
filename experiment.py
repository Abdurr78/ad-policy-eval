"""Simulated online A/B testing with the user as the unit of analysis.

Each user has one context and receives ``IMPRESSIONS_PER_USER`` impressions.
The primary metric is the user's click-through rate. Impressions from one user
are correlated, so they are never treated as independent observations.
"""

from __future__ import annotations

import hashlib
import logging
from dataclasses import dataclass
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats
from scipy.optimize import brentq
from statsmodels.stats.power import NormalIndPower
from statsmodels.stats.proportion import proportion_confint

import config
from data_generator import AdEnvironment, sample_actions
from policies import Policy

logger = logging.getLogger(__name__)

M = config.IMPRESSIONS_PER_USER
SUPPORT = np.arange(M + 1) / M  # possible values of a user's CTR


# --------------------------------------------------------------------------- #
# Assignment
# --------------------------------------------------------------------------- #
def assign_variant(user_id: str, salt: str) -> str:
    """Stable 50/50 bucketing from a salted SHA-256 hash."""
    digest = hashlib.sha256(f"{salt}:{user_id}".encode()).hexdigest()
    return "treatment" if int(digest[:12], 16) % 10_000 < 5_000 else "control"


def srm_check(n_control: int, n_treatment: int) -> dict[str, float | bool]:
    """Chi-square sample ratio mismatch test against a 50/50 split."""
    total = n_control + n_treatment
    result = stats.chisquare([n_control, n_treatment], [total / 2, total / 2])
    return {
        "n_control": int(n_control),
        "n_treatment": int(n_treatment),
        "p_value": float(result.pvalue),
        "passed": bool(result.pvalue >= config.SRM_ALPHA),
    }


# --------------------------------------------------------------------------- #
# Fast user-level simulation
# --------------------------------------------------------------------------- #
def per_impression_ctr(
    policy: Policy, env: AdEnvironment, X: np.ndarray
) -> np.ndarray:
    """Each user's true click probability per impression under ``policy``."""
    return np.sum(policy.action_probs(X) * env.click_probabilities(X), axis=1)


def metric_distribution(q: np.ndarray) -> np.ndarray:
    """Distribution of the user-level CTR over a population.

    A user's impressions are independent Bernoulli(q_u) draws once the random ad
    choice is averaged out, so clicks are Binomial(M, q_u). Users drawn from the
    population therefore follow this mixture, which lets simulations sample
    counts per outcome instead of users one by one.
    """
    pmf = stats.binom.pmf(np.arange(M + 1)[None, :], M, q[:, None]).mean(axis=0)
    return pmf / pmf.sum()


def moments(counts: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Sample size, mean and standard deviation from outcome counts."""
    n = counts.sum(axis=-1)
    mean = counts @ SUPPORT / n
    variance = (counts @ SUPPORT**2 - n * mean**2) / (n - 1)
    return n, mean, np.sqrt(np.maximum(variance, 0.0))


def welch_from_counts(control: np.ndarray, treatment: np.ndarray) -> np.ndarray:
    """Two-sided Welch p-values from rows of outcome counts."""
    n_c, mean_c, std_c = moments(control)
    n_t, mean_t, std_t = moments(treatment)
    return np.asarray(
        stats.ttest_ind_from_stats(
            mean_t, std_t, n_t, mean_c, std_c, n_c, equal_var=False
        ).pvalue
    )


# --------------------------------------------------------------------------- #
# Power analysis and A/A testing
# --------------------------------------------------------------------------- #
def run_pilot(q: np.ndarray, rng: np.random.Generator) -> dict[str, float]:
    """Simulate a pilot on the control policy to get baseline mean and SD."""
    metric = rng.binomial(M, q) / M
    return {
        "n_users": int(len(q)),
        "mean": float(metric.mean()),
        "std": float(metric.std(ddof=1)),
    }


def required_sample_size(std: float, mde_abs: float) -> int:
    """Users per arm for a two-sided test at the configured alpha and power."""
    if std <= 0 or mde_abs <= 0:
        raise ValueError("std and mde_abs must be positive")
    n = NormalIndPower().solve_power(
        effect_size=mde_abs / std, alpha=config.ALPHA, power=config.POWER, ratio=1.0
    )
    return int(np.ceil(n))


def analytic_power(std: float, mde_abs: float, n: int) -> float:
    """Normal-approximation power at ``n`` users per arm."""
    return float(
        NormalIndPower().power(
            effect_size=mde_abs / std, nobs1=n, alpha=config.ALPHA, ratio=1.0
        )
    )


def power_curve(
    q: np.ndarray,
    pilot: dict[str, float],
    n_required: int,
    n_sims: int,
    rng: np.random.Generator,
) -> pd.DataFrame:
    """Empirical against analytic power when the true lift equals the MDE."""
    pmf_c = metric_distribution(q)
    pmf_t = metric_distribution(np.clip(q * (1 + config.MDE_RELATIVE), 0, 1))
    mde_abs = pilot["mean"] * config.MDE_RELATIVE
    rows = []
    for fraction in (0.25, 0.5, 0.75, 1.0, 1.5):
        n = max(int(np.ceil(n_required * fraction)), 2)
        p = welch_from_counts(
            rng.multinomial(n, pmf_c, size=n_sims),
            rng.multinomial(n, pmf_t, size=n_sims),
        )
        rows.append(
            {
                "n_per_arm": n,
                "empirical_power": float((p < config.ALPHA).mean()),
                "analytic_power": analytic_power(pilot["std"], mde_abs, n),
                "is_design_size": fraction == 1.0,
            }
        )
    return pd.DataFrame(rows)


def run_aa_tests(
    q: np.ndarray, n_per_arm: int, n_tests: int, rng: np.random.Generator
) -> tuple[np.ndarray, dict[str, float]]:
    """Many tests with identical arms: p-values should be uniform."""
    pmf = metric_distribution(q)
    p = welch_from_counts(
        rng.multinomial(n_per_arm, pmf, size=n_tests),
        rng.multinomial(n_per_arm, pmf, size=n_tests),
    )
    hits = int((p < config.ALPHA).sum())
    low, high = proportion_confint(hits, n_tests, method="wilson")
    summary = {
        "n_tests": n_tests,
        "false_positive_rate": hits / n_tests,
        "fpr_ci_low": float(low),
        "fpr_ci_high": float(high),
        "ks_p_value": float(stats.kstest(p, "uniform").pvalue),
    }
    return p, summary


# --------------------------------------------------------------------------- #
# Sequential testing
# --------------------------------------------------------------------------- #
def crossing_probability(bounds: np.ndarray, n_nodes: int = 200) -> float:
    """P(|Z_k| >= bounds[k] at any look) under the null, equally spaced looks.

    Uses the Armitage-McPherson recursion: the score process S_k = Z_k*sqrt(t_k)
    has independent Gaussian increments, so the density of paths that have not
    yet stopped is propagated by Gauss-Legendre quadrature.
    """
    looks = len(bounds)
    step_sd = np.sqrt(1.0 / looks)
    times = np.arange(1, looks + 1) / looks
    nodes, weights = np.polynomial.legendre.leggauss(n_nodes)
    limit = bounds[0] * np.sqrt(times[0])
    grid, w = nodes * limit, weights * limit
    density = stats.norm.pdf(grid, scale=step_sd)
    for k in range(1, looks):
        limit = bounds[k] * np.sqrt(times[k])
        new_grid, new_w = nodes * limit, weights * limit
        kernel = stats.norm.pdf(new_grid[:, None] - grid[None, :], scale=step_sd)
        density = kernel @ (w * density)
        grid, w = new_grid, new_w
    return float(1.0 - np.sum(w * density))


def group_sequential_bounds(
    kind: str, looks: int = config.N_LOOKS, alpha: float = config.ALPHA
) -> np.ndarray:
    """Two-sided z boundaries for ``pocock`` or ``obrien_fleming`` designs."""
    times = np.arange(1, looks + 1) / looks
    if kind == "pocock":
        shape = np.ones(looks)
    elif kind == "obrien_fleming":
        shape = 1.0 / np.sqrt(times)
    else:
        raise ValueError(f"unknown boundary: {kind!r}")
    constant = brentq(lambda c: crossing_probability(c * shape) - alpha, 1.0, 5.0)
    return constant * shape


def peeking_demo(
    q: np.ndarray, n_per_arm: int, n_sims: int, rng: np.random.Generator
) -> pd.DataFrame:
    """A/A tests with interim looks: naive testing against proper boundaries."""
    looks = config.N_LOOKS
    pmf = metric_distribution(q)
    edges = np.linspace(0, n_per_arm, looks + 1).round().astype(int)
    blocks = np.diff(edges)
    cumulative = []
    for _ in range(2):
        counts = np.stack(
            [rng.multinomial(b, pmf, size=n_sims) for b in blocks], axis=1
        )
        cumulative.append(counts.cumsum(axis=1))
    p = welch_from_counts(cumulative[0], cumulative[1])  # (n_sims, looks)
    z = stats.norm.isf(p / 2.0)

    naive = np.full(looks, stats.norm.isf(config.ALPHA / 2))
    methods = {
        "naive (z=1.96 every look)": naive,
        "Pocock": group_sequential_bounds("pocock"),
        "O'Brien-Fleming": group_sequential_bounds("obrien_fleming"),
    }
    rows = []
    for method, bounds in methods.items():
        rejected = np.maximum.accumulate(z >= bounds, axis=1)
        for k in range(looks):
            rows.append(
                {
                    "method": method,
                    "look": k + 1,
                    "users_per_arm": int(edges[k + 1]),
                    "z_boundary": float(bounds[k]),
                    "cumulative_false_positive_rate": float(rejected[:, k].mean()),
                }
            )
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------- #
# Analysis
# --------------------------------------------------------------------------- #
def bootstrap_difference(
    control: np.ndarray,
    treatment: np.ndarray,
    control_mean_for_lift: float,
    n_boot: int,
    rng: np.random.Generator,
) -> dict[str, list[float]]:
    """Percentile bootstrap CIs of the absolute and relative difference.

    ``control_mean_for_lift`` is the raw control mean; CUPED-adjusted arms are
    expressed relative to it so both analyses share a denominator.
    """
    absolute = np.empty(n_boot)
    relative = np.empty(n_boot)
    offset = control_mean_for_lift - control.mean()
    for b in range(n_boot):
        c = control[rng.integers(0, len(control), len(control))].mean()
        t = treatment[rng.integers(0, len(treatment), len(treatment))].mean()
        absolute[b] = t - c
        relative[b] = (t - c) / (c + offset)
    return {
        "absolute_ci": np.quantile(absolute, [0.025, 0.975]).tolist(),
        "relative_ci": np.quantile(relative, [0.025, 0.975]).tolist(),
    }


def compare_arms(
    control: np.ndarray,
    treatment: np.ndarray,
    control_mean_for_lift: float,
    n_boot: int,
    rng: np.random.Generator,
) -> dict[str, object]:
    """Welch t-test, confidence intervals and lift for one metric."""
    test = stats.ttest_ind(treatment, control, equal_var=False)
    interval = test.confidence_interval(1 - config.ALPHA)
    difference = float(treatment.mean() - control.mean())
    boot = bootstrap_difference(
        control, treatment, control_mean_for_lift, n_boot, rng
    )
    return {
        "difference": difference,
        "relative_lift": difference / control_mean_for_lift,
        "t_statistic": float(test.statistic),
        "p_value": float(test.pvalue),
        "welch_ci": [float(interval.low), float(interval.high)],
        "bootstrap_ci": boot["absolute_ci"],
        "relative_bootstrap_ci": boot["relative_ci"],
    }


def cuped_adjust(
    metric: np.ndarray, covariate: np.ndarray
) -> tuple[np.ndarray, float]:
    """CUPED: remove the part of the metric explained by a pre-period covariate."""
    variance = np.var(covariate, ddof=1)
    if variance == 0:
        return metric.copy(), 0.0
    theta = float(np.cov(metric, covariate, ddof=1)[0, 1] / variance)
    return metric - theta * (covariate - covariate.mean()), theta


def diversity_metrics(item_counts: np.ndarray) -> dict[str, float]:
    """Normalised entropy of shown ads and the share of the most shown ad."""
    share = item_counts / item_counts.sum()
    nonzero = share[share > 0]
    return {
        "entropy": float(-(nonzero * np.log(nonzero)).sum() / np.log(len(share))),
        "top_item_share": float(share.max()),
    }


def check_guardrails(
    control: dict[str, float], treatment: dict[str, float]
) -> list[dict[str, object]]:
    """Evaluate the diversity guardrails of treatment relative to control."""
    drop = 100.0 * (control["entropy"] - treatment["entropy"]) / control["entropy"]
    increase = treatment["top_item_share"] - control["top_item_share"]
    return [
        {
            "name": "item entropy drop (%)",
            "value": float(drop),
            "limit": config.MAX_ENTROPY_DROP_PCT,
            "passed": bool(drop <= config.MAX_ENTROPY_DROP_PCT),
        },
        {
            "name": "top item share increase",
            "value": float(increase),
            "limit": config.MAX_TOP_SHARE_INCREASE,
            "passed": bool(increase <= config.MAX_TOP_SHARE_INCREASE),
        },
    ]


def decide(result: dict[str, object]) -> tuple[str, list[str]]:
    """Apply the pre-registered shipping rules."""
    cuped = result["cuped"]
    reasons = []
    if not result["srm"]["passed"]:
        reasons.append("sample ratio mismatch: the experiment cannot be trusted")
    if cuped["p_value"] >= config.ALPHA:
        reasons.append(
            f"no significant difference (CUPED p = {cuped['p_value']:.3f})"
        )
    elif cuped["difference"] <= 0:
        reasons.append("treatment is significantly worse than control")
    failed = [g["name"] for g in result["guardrails"] if not g["passed"]]
    if failed:
        reasons.append("guardrail breached: " + ", ".join(failed))
    if reasons:
        return "NO-SHIP", reasons
    return "SHIP", ["significant CTR gain, split healthy, all guardrails passed"]


@dataclass
class Experiment:
    """Definition of one A/B test."""

    key: str
    title: str
    hypothesis: str
    control: Policy
    treatment: Policy


def run_ab_test(
    experiment: Experiment,
    env: AdEnvironment,
    n_per_arm: int,
    n_boot: int,
    rng: np.random.Generator,
) -> tuple[dict[str, object], pd.DataFrame]:
    """Simulate and analyse one A/B test.

    Returns the result dictionary and a user-level table.
    """
    n_users = int(np.ceil(2 * n_per_arm * config.ENROLMENT_BUFFER))
    salt = f"{experiment.key}-seed{config.SEED}"
    user_ids = np.array([f"{experiment.key}-user-{i:07d}" for i in range(n_users)])
    X = env.sample_contexts(n_users, rng)
    pre_ctr = env.pre_period_ctr(X, rng)  # measured before assignment
    variants = np.array([assign_variant(u, salt) for u in user_ids])

    ctr = np.empty(n_users)
    truth: dict[str, float] = {}
    item_counts: dict[str, np.ndarray] = {}
    for arm, policy in (
        ("control", experiment.control),
        ("treatment", experiment.treatment),
    ):
        members = np.flatnonzero(variants == arm)
        probs = policy.action_probs(X[members])
        click_probs = env.click_probabilities(X[members])
        rows = np.repeat(np.arange(len(members)), M)
        actions = sample_actions(probs[rows], rng)
        clicks = rng.random(len(rows)) < click_probs[rows, actions]
        ctr[members] = clicks.reshape(len(members), M).mean(axis=1)
        item_counts[arm] = np.bincount(actions, minlength=env.n_items)
        # Simulation-only reference: the lift we would see with infinite data.
        truth[arm] = float(
            np.sum(
                policy.action_probs(X) * env.click_probabilities(X), axis=1
            ).mean()
        )

    is_c, is_t = variants == "control", variants == "treatment"
    adjusted, theta = cuped_adjust(ctr, pre_ctr)
    control_mean = float(ctr[is_c].mean())
    raw = compare_arms(ctr[is_c], ctr[is_t], control_mean, n_boot, rng)
    cuped = compare_arms(adjusted[is_c], adjusted[is_t], control_mean, n_boot, rng)

    def pooled_variance(values: np.ndarray) -> float:
        parts = (values[is_c], values[is_t])
        return sum((len(v) - 1) * v.var(ddof=1) for v in parts) / (n_users - 2)

    def width(analysis: dict[str, object]) -> float:
        low, high = analysis["welch_ci"]
        return high - low

    diversity = {arm: diversity_metrics(c) for arm, c in item_counts.items()}
    result: dict[str, object] = {
        "key": experiment.key,
        "title": experiment.title,
        "hypothesis": experiment.hypothesis,
        "control_policy": experiment.control.name,
        "treatment_policy": experiment.treatment.name,
        "n_per_arm_required": int(n_per_arm),
        "srm": srm_check(int(is_c.sum()), int(is_t.sum())),
        "control_mean": control_mean,
        "treatment_mean": float(ctr[is_t].mean()),
        "raw": raw,
        "cuped": cuped,
        "cuped_theta": theta,
        "covariate_correlation": float(np.corrcoef(ctr, pre_ctr)[0, 1]),
        "variance_reduction_pct": 100.0
        * (1.0 - pooled_variance(adjusted) / pooled_variance(ctr)),
        "ci_width_reduction_pct": 100.0 * (1.0 - width(cuped) / width(raw)),
        "diversity": diversity,
        "guardrails": check_guardrails(diversity["control"], diversity["treatment"]),
        "simulation_true_lift": truth["treatment"] / truth["control"] - 1.0,
    }
    result["decision"], result["decision_reasons"] = decide(result)
    users = pd.DataFrame(
        {
            "user_id": user_ids,
            "variant": variants,
            "ctr": ctr,
            "pre_period_ctr": pre_ctr,
            "cuped_ctr": adjusted,
        }
    )
    logger.info(
        "%s: lift %+.2f%%, %s",
        experiment.key,
        100 * cuped["relative_lift"],
        result["decision"],
    )
    return result, users


# --------------------------------------------------------------------------- #
# Reporting
# --------------------------------------------------------------------------- #
def write_decision_memo(
    result: dict[str, object], pilot: dict[str, float], path: Path
) -> None:
    """Write a one-page markdown decision memo."""
    raw, cuped, srm = result["raw"], result["cuped"], result["srm"]

    def row(label: str, a: dict[str, object]) -> str:
        low, high = a["welch_ci"]
        boot_low, boot_high = a["bootstrap_ci"]
        rel_low, rel_high = a["relative_bootstrap_ci"]
        return (
            f"| {label} | {a['difference']:+.4f} | [{low:+.4f}, {high:+.4f}] | "
            f"[{boot_low:+.4f}, {boot_high:+.4f}] | {a['relative_lift']:+.2%} "
            f"[{rel_low:+.2%}, {rel_high:+.2%}] | {a['p_value']:.3g} |"
        )

    guardrails = "\n".join(
        f"| {g['name']} | {g['value']:+.3f} | {g['limit']:g} | "
        f"{'PASS' if g['passed'] else 'FAIL'} |"
        for g in result["guardrails"]
    )
    reasons = "\n".join(f"- {r}" for r in result["decision_reasons"])
    diversity = result["diversity"]
    memo = f"""# Decision memo: {result['title']}

**Recommendation: {result['decision']}**

{reasons}

*This is a simulated experiment on synthetic data.*

## Hypothesis
{result['hypothesis']}

Control: `{result['control_policy']}`. Treatment: `{result['treatment_policy']}`.

## Design
- Unit of randomisation and analysis: user, {M} impressions each.
- Primary metric: per-user CTR.
- Baseline from pilot: mean {pilot['mean']:.4f}, SD {pilot['std']:.4f}.
- Minimum detectable effect: {config.MDE_RELATIVE:.0%} relative.
- Required: {result['n_per_arm_required']:,} users per arm (alpha {config.ALPHA}, power {config.POWER:.0%}).
- Enrolled: {srm['n_control']:,} control, {srm['n_treatment']:,} treatment.
- Sample ratio mismatch: p = {srm['p_value']:.3f} ({'PASS' if srm['passed'] else 'FAIL'}).

## Primary metric
Control CTR {result['control_mean']:.4f}, treatment CTR {result['treatment_mean']:.4f}.

| Analysis | Difference | Welch 95% CI | Bootstrap 95% CI | Relative lift [95% CI] | p-value |
|---|---|---|---|---|---|
{row('Unadjusted', raw)}
{row('CUPED (decision)', cuped)}

CUPED used theta = {result['cuped_theta']:.3f}. The covariate correlates
{result['covariate_correlation']:.2f} with the metric, which cut variance by
{result['variance_reduction_pct']:.1f}% and narrowed the interval by
{result['ci_width_reduction_pct']:.1f}%.

## Guardrails
| Guardrail | Observed | Limit | Status |
|---|---|---|---|
{guardrails}

Normalised item entropy: control {diversity['control']['entropy']:.3f}, treatment
{diversity['treatment']['entropy']:.3f}. Top item share: control
{diversity['control']['top_item_share']:.1%}, treatment
{diversity['treatment']['top_item_share']:.1%}.

## Shipping rules (fixed before the test)
Ship only if all hold: no sample ratio mismatch (p >= {config.SRM_ALPHA}); CUPED
difference positive with p < {config.ALPHA}; entropy falls by at most
{config.MAX_ENTROPY_DROP_PCT:.0f}%; top item share rises by at most
{config.MAX_TOP_SHARE_INCREASE:.0%}.

## Simulation-only check (not used for the decision)
The true lift in the simulator is {result['simulation_true_lift']:+.2%}.
"""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(memo, encoding="utf-8")


def plot_aa_and_power(
    p_values: np.ndarray, curve: pd.DataFrame, path: Path
) -> None:
    """A/A p-value histogram next to the power curve."""
    with plt.rc_context(config.PLOT_RC):
        fig, (left, right) = plt.subplots(1, 2, figsize=(9, 3.4))
        left.hist(p_values, bins=20, range=(0, 1), color=config.COLORS["control"])
        left.axhline(len(p_values) / 20, color="black", ls="--", lw=0.8)
        left.set_title("A/A p-values (dashed: uniform)")
        left.set_xlabel("p-value")
        right.plot(curve.n_per_arm, curve.analytic_power, label="analytic")
        right.plot(curve.n_per_arm, curve.empirical_power, "o", label="simulated")
        right.axhline(config.POWER, color="black", ls="--", lw=0.8)
        right.set_title("Power when true lift equals the MDE")
        right.set_xlabel("users per arm")
        right.legend()
        fig.tight_layout()
        fig.savefig(path)
        plt.close(fig)


def plot_peeking(table: pd.DataFrame, path: Path) -> None:
    """Cumulative false-positive rate over interim looks."""
    with plt.rc_context(config.PLOT_RC):
        fig, ax = plt.subplots(figsize=(7, 3.6))
        for method, group in table.groupby("method", sort=False):
            ax.plot(
                group.look, group.cumulative_false_positive_rate, "o-",
                label=method, markersize=4,
                color=config.COLORS["bad"] if method.startswith("naive") else None,
            )
        ax.axhline(config.ALPHA, color="black", ls="--", lw=0.8)
        ax.set_xlabel("interim look")
        ax.set_ylabel("A/A false-positive rate so far")
        ax.set_title("Peeking inflates false positives")
        ax.legend()
        fig.tight_layout()
        fig.savefig(path)
        plt.close(fig)


def plot_ab_results(results: list[dict[str, object]], path: Path) -> None:
    """Relative lift with confidence intervals, unadjusted and CUPED."""
    with plt.rc_context(config.PLOT_RC):
        fig, axes = plt.subplots(
            1, len(results), figsize=(5 * len(results), 2.8), sharex=True
        )
        for ax, result in zip(np.atleast_1d(axes), results):
            for y, (label, key) in enumerate((("CUPED", "cuped"), ("raw", "raw"))):
                a = result[key]
                low, high = a["relative_bootstrap_ci"]
                lift = a["relative_lift"]
                ax.errorbar(
                    100 * lift, y,
                    xerr=[[100 * (lift - low)], [100 * (high - lift)]],
                    fmt="o", capsize=4,
                    color=config.COLORS["treatment" if key == "cuped" else "control"],
                )
            ax.axvline(0, color="black", lw=0.8)
            ax.set_yticks([0, 1], ["CUPED", "raw"])
            ax.set_ylim(-0.6, 1.6)
            ax.set_title(f"{result['treatment_policy']} vs {result['control_policy']}"
                         f": {result['decision']}")
            ax.set_xlabel("relative CTR lift (%), 95% CI")
        fig.tight_layout()
        fig.savefig(path)
        plt.close(fig)
