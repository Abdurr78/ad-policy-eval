"""Off-policy evaluation: estimate a new policy's CTR from old logs.

Estimators, with ``w = pi(a|x) / p(a|x)`` (optionally clipped):

* DM     mean over rows of  sum_a pi(a|x) q_hat(x, a)
* IPW    mean of  w * r
* SNIPW  sum(w * r) / sum(w)
* DR     DM term + w * (r - q_hat(x, a))

``q_hat`` is a cross-fitted per-ad ridge regression (a linear probability
model). It is deliberately simple and therefore misspecified, which is the usual
situation in practice and shows what doubly robust correction buys.

Bootstrap intervals resample log rows and hold ``q_hat`` fixed, so they reflect
sampling noise but not reward-model bias or refitting noise.
"""

from __future__ import annotations

import logging
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import kendalltau, spearmanr

import config
from data_generator import AdEnvironment, LoggedData, true_policy_value
from policies import Policy

logger = logging.getLogger(__name__)

ESTIMATORS: tuple[str, ...] = ("DM", "IPW", "SNIPW", "DR")


def clip_label(clip: float) -> str:
    """Readable name of a clipping threshold."""
    return "none" if np.isinf(clip) else f"{clip:g}"


# --------------------------------------------------------------------------- #
# Reward model
# --------------------------------------------------------------------------- #
def cross_fit_q(
    log: LoggedData,
    n_items: int,
    rng: np.random.Generator,
    n_folds: int = config.CROSS_FIT_FOLDS,
    ridge: float = config.REWARD_MODEL_RIDGE,
) -> np.ndarray:
    """Cross-fitted reward predictions ``q_hat`` of shape ``(n, K)``.

    Each row is predicted by models that were not trained on it. Slopes are
    ridge-penalised; intercepts are not. An ad with no training rows in a fold
    falls back to that fold's overall click rate.
    """
    n = len(log)
    Z = np.column_stack([np.ones(n), log.X])
    penalty = ridge * np.eye(Z.shape[1])
    penalty[0, 0] = 1e-8
    folds = rng.permutation(n) % n_folds
    q_hat = np.empty((n, n_items))
    for fold in range(n_folds):
        train, test = folds != fold, folds == fold
        Z_train = Z[train]
        r_train = log.rewards[train].astype(float)
        a_train = log.actions[train]
        coefs = np.zeros((n_items, Z.shape[1]))
        for item in range(n_items):
            mask = a_train == item
            if not mask.any():
                coefs[item, 0] = r_train.mean()
                continue
            Za = Z_train[mask]
            coefs[item] = np.linalg.solve(Za.T @ Za + penalty, Za.T @ r_train[mask])
        q_hat[test] = np.clip(Z[test] @ coefs.T, 0.0, 1.0)
    return q_hat


# --------------------------------------------------------------------------- #
# Estimators and bootstrap
# --------------------------------------------------------------------------- #
def estimator_terms(
    log: LoggedData,
    target_probs: np.ndarray,
    q_hat: np.ndarray,
    clips: tuple[float, ...] = config.CLIP_THRESHOLDS,
) -> tuple[list[tuple[str, float]], np.ndarray, np.ndarray]:
    """Per-row numerator and denominator terms of every estimator.

    Returns the ``(estimator, clip)`` keys and two ``(n, m)`` matrices such that
    each estimate equals ``sum(numerator) / sum(denominator)``.
    """
    n = len(log)
    rows = np.arange(n)
    if target_probs.shape != q_hat.shape or len(target_probs) != n:
        raise ValueError("target_probs, q_hat and log have inconsistent shapes")
    if (log.propensities <= 0).any():
        raise ValueError("logging propensities must be strictly positive")
    raw_w = target_probs[rows, log.actions] / log.propensities
    direct = np.sum(target_probs * q_hat, axis=1)
    residual = log.rewards - q_hat[rows, log.actions]
    ones = np.ones(n)

    keys: list[tuple[str, float]] = [("DM", float("inf"))]
    numerators, denominators = [direct], [ones]
    for clip in clips:
        w = np.minimum(raw_w, clip)
        keys += [("IPW", clip), ("SNIPW", clip), ("DR", clip)]
        numerators += [w * log.rewards, w * log.rewards, direct + w * residual]
        denominators += [ones, w, ones]
    return keys, np.column_stack(numerators), np.column_stack(denominators)


def bootstrap_estimates(
    numerators: np.ndarray,
    denominators: np.ndarray,
    n_boot: int,
    rng: np.random.Generator,
) -> np.ndarray:
    """Bootstrap replicates ``(n_boot, m)``, sharing resamples across estimators."""
    n = len(numerators)
    out = np.empty((n_boot, numerators.shape[1]))
    for b in range(n_boot):
        counts = np.bincount(rng.integers(0, n, n), minlength=n).astype(float)
        out[b] = (counts @ numerators) / np.maximum(counts @ denominators, 1e-12)
    return out


def evaluate_policy(
    log: LoggedData,
    target_probs: np.ndarray,
    q_hat: np.ndarray,
    n_boot: int,
    rng: np.random.Generator,
    clips: tuple[float, ...] = config.CLIP_THRESHOLDS,
) -> pd.DataFrame:
    """Point estimates and percentile bootstrap CIs for every estimator."""
    keys, num, den = estimator_terms(log, target_probs, q_hat, clips)
    estimates = num.sum(axis=0) / np.maximum(den.sum(axis=0), 1e-12)
    boot = bootstrap_estimates(num, den, n_boot, rng)
    tail = (1.0 - config.CI_LEVEL) / 2.0
    low, high = np.quantile(boot, [tail, 1.0 - tail], axis=0)
    return pd.DataFrame(
        {
            "estimator": [k[0] for k in keys],
            "clip": [clip_label(k[1]) for k in keys],
            "estimate": estimates,
            "ci_low": low,
            "ci_high": high,
        }
    )


# --------------------------------------------------------------------------- #
# Validation study
# --------------------------------------------------------------------------- #
def run_validation_study(
    env: AdEnvironment,
    target: Policy,
    true_value: float,
    settings: config.RunSettings,
    rng: np.random.Generator,
) -> pd.DataFrame:
    """Repeat estimation on fresh logs and summarise bias, variance and coverage."""
    records: list[pd.DataFrame] = []
    for logger_name in ("uniform", "biased"):
        for n in settings.validation_sizes:
            logger.info("Validation: %s log, n=%d", logger_name, n)
            for rep in range(settings.validation_reps):
                log = env.generate_log(n, logger_name, rng)
                q_hat = cross_fit_q(log, env.n_items, rng)
                result = evaluate_policy(
                    log,
                    target.action_probs(log.X),
                    q_hat,
                    settings.validation_bootstrap,
                    rng,
                )
                records.append(result.assign(log=logger_name, n=n, rep=rep))
    raw = pd.concat(records, ignore_index=True)
    raw["error"] = raw["estimate"] - true_value
    raw["covered"] = (raw["ci_low"] <= true_value) & (true_value <= raw["ci_high"])
    raw["width"] = raw["ci_high"] - raw["ci_low"]
    raw["sq_error"] = raw["error"] ** 2
    summary = (
        raw.groupby(["log", "n", "estimator", "clip"], sort=False)
        .agg(
            mean_estimate=("estimate", "mean"),
            bias=("error", "mean"),
            variance=("estimate", "var"),
            mse=("sq_error", "mean"),
            coverage=("covered", "mean"),
            ci_width=("width", "mean"),
        )
        .reset_index()
    )
    summary["rmse"] = np.sqrt(summary.pop("mse"))
    summary["true_value"] = true_value
    return summary


def choose_best_estimator(summary: pd.DataFrame) -> tuple[str, str]:
    """Estimator and clip with the lowest mean RMSE at the largest sample size.

    The largest size is used because it is closest to the size of the logs on
    which policies are actually ranked.
    """
    largest = summary[summary["n"] == summary["n"].max()]
    best = largest.groupby(["estimator", "clip"])["rmse"].mean().idxmin()
    return str(best[0]), str(best[1])


# --------------------------------------------------------------------------- #
# Policy ranking
# --------------------------------------------------------------------------- #
def rank_policies(
    logs: dict[str, LoggedData],
    probs_on_logs: dict[str, dict[str, np.ndarray]],
    true_values: dict[str, float],
    best: tuple[str, str],
    control: str,
    n_boot: int,
    rng: np.random.Generator,
) -> pd.DataFrame:
    """Estimate every policy on each held-out log and compare with the truth.

    ``probs_on_logs[log_name][policy_name]`` holds action probabilities on that
    log's contexts. Differences from ``control`` are bootstrapped on paired
    resamples, which is much tighter than comparing two separate intervals.
    """
    estimator, clip_name = best
    clip = float("inf") if clip_name == "none" else float(clip_name)
    frames = []
    for log_name, log in logs.items():
        n_items = next(iter(probs_on_logs[log_name].values())).shape[1]
        q_hat = cross_fit_q(log, n_items, rng)
        names = list(probs_on_logs[log_name])
        nums, dens = [], []
        for name in names:
            keys, num, den = estimator_terms(
                log, probs_on_logs[log_name][name], q_hat, (clip,)
            )
            column = keys.index(
                (estimator, float("inf") if estimator == "DM" else clip)
            )
            nums.append(num[:, column])
            dens.append(den[:, column])
        num, den = np.column_stack(nums), np.column_stack(dens)
        estimates = num.sum(axis=0) / den.sum(axis=0)
        boot = bootstrap_estimates(num, den, n_boot, rng)
        low, high = np.quantile(boot, [0.025, 0.975], axis=0)
        c = names.index(control)
        diff_low, diff_high = np.quantile(
            boot - boot[:, [c]], [0.025, 0.975], axis=0
        )
        frame = pd.DataFrame(
            {
                "log": log_name,
                "policy": names,
                "estimator": estimator,
                "clip": clip_name,
                "estimate": estimates,
                "ci_low": low,
                "ci_high": high,
                "diff_vs_control": estimates - estimates[c],
                "diff_ci_low": diff_low,
                "diff_ci_high": diff_high,
                "true_value": [true_values[n] for n in names],
            }
        )
        frame["estimated_rank"] = frame["estimate"].rank(ascending=False).astype(int)
        frame["true_rank"] = frame["true_value"].rank(ascending=False).astype(int)
        frames.append(frame)
    return pd.concat(frames, ignore_index=True)


def ranking_agreement(ranking: pd.DataFrame) -> dict[str, dict[str, float | bool]]:
    """Rank correlation between estimated and true values, per log."""
    out: dict[str, dict[str, float | bool]] = {}
    for log_name, group in ranking.groupby("log"):
        out[str(log_name)] = {
            "spearman": float(spearmanr(group.estimate, group.true_value).statistic),
            "kendall": float(kendalltau(group.estimate, group.true_value).statistic),
            "top_policy_correct": bool(
                group.estimate.idxmax() == group.true_value.idxmax()
            ),
        }
    return out


# --------------------------------------------------------------------------- #
# Plots
# --------------------------------------------------------------------------- #
def plot_error_vs_n(summary: pd.DataFrame, path: Path) -> None:
    """RMSE, absolute bias and CI coverage against sample size (no clipping)."""
    data = summary[summary["clip"] == "none"]
    metrics = (("rmse", "RMSE"), ("bias", "|bias|"), ("coverage", "95% CI coverage"))
    with plt.rc_context(config.PLOT_RC):
        fig, axes = plt.subplots(2, 3, figsize=(11, 6), sharex=True, sharey="col")
        for row, log_name in enumerate(("uniform", "biased")):
            for col, (metric, label) in enumerate(metrics):
                ax = axes[row, col]
                for estimator in ESTIMATORS:
                    d = data[(data.log == log_name) & (data.estimator == estimator)]
                    values = d[metric].abs() if metric == "bias" else d[metric]
                    ax.plot(
                        d.n, values, "o-", color=config.COLORS[estimator],
                        label=estimator, markersize=4,
                    )
                ax.set_xscale("log")
                if metric == "coverage":
                    ax.axhline(config.CI_LEVEL, color="black", ls="--", lw=0.8)
                    ax.set_ylim(0, 1.03)
                else:
                    ax.set_yscale("log")
                ax.set_title(f"{label}, {log_name} log")
                if row == 1:
                    ax.set_xlabel("logged impressions")
        axes[0, 0].legend()
        fig.tight_layout()
        fig.savefig(path)
        plt.close(fig)


def plot_clipping(summary: pd.DataFrame, path: Path) -> None:
    """RMSE by clipping threshold on the biased log."""
    data = summary[summary["log"] == "biased"]
    order = [clip_label(c) for c in config.CLIP_THRESHOLDS]
    with plt.rc_context(config.PLOT_RC):
        fig, axes = plt.subplots(1, 3, figsize=(11, 3.4), sharey=True)
        for ax, estimator in zip(axes, ("IPW", "SNIPW", "DR")):
            for n, group in data[data.estimator == estimator].groupby("n"):
                values = group.set_index("clip").reindex(order)["rmse"]
                ax.plot(order, values, "o-", label=f"n={n:,}", markersize=4)
            ax.set_title(f"{estimator}, biased log")
            ax.set_xlabel("weight clipping threshold")
            ax.set_yscale("log")
        axes[0].set_ylabel("RMSE")
        axes[0].legend()
        fig.tight_layout()
        fig.savefig(path)
        plt.close(fig)


def plot_estimated_vs_true(ranking: pd.DataFrame, path: Path) -> None:
    """Estimated value (with CI) against true value for every policy."""
    with plt.rc_context(config.PLOT_RC):
        fig, axes = plt.subplots(1, 2, figsize=(10, 3.8), sharey=True)
        for ax, (log_name, group) in zip(axes, ranking.groupby("log", sort=False)):
            group = group.sort_values("true_value")
            positions = np.arange(len(group))
            ax.errorbar(
                group.estimate, positions,
                xerr=[group.estimate - group.ci_low, group.ci_high - group.estimate],
                fmt="o", color=config.COLORS["DR"], label="estimate (95% CI)",
            )
            ax.plot(group.true_value, positions, "x", color="black", label="truth")
            ax.set_yticks(positions, group.policy)
            ax.set_title(f"{log_name} log")
            ax.set_xlabel("policy CTR")
        axes[0].legend(loc="lower right")
        fig.tight_layout()
        fig.savefig(path)
        plt.close(fig)


def policy_true_values(
    policies: dict[str, Policy], contexts: np.ndarray, click_probs: np.ndarray
) -> dict[str, float]:
    """Exact value of each policy on a large reference set of contexts."""
    return {
        name: true_policy_value(policy.action_probs(contexts), click_probs)
        for name, policy in policies.items()
    }
