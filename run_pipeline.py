"""Run the whole project: data, training, offline evaluation and experiments.

Usage::

    python run_pipeline.py            # full run
    python run_pipeline.py --quick    # fast smoke run with small samples
"""

from __future__ import annotations

import argparse
import json
import logging
import time
from pathlib import Path

import numpy as np
import pandas as pd

import config
import experiment as ex
import offline_eval as ope
from data_generator import AdEnvironment, LoggedData
from policies import (
    GBMCTRPolicy,
    LinUCBPolicy,
    LogisticCTRPolicy,
    Policy,
    PopularityPolicy,
    RandomPolicy,
    save_policy,
)

logger = logging.getLogger("pipeline")

CONTROL = "logistic"  # the current "production" policy
CANDIDATES = ("popularity", "gbm", "linucb")  # challengers eligible to ship


def write_json(obj: object, path: Path) -> None:
    """Write JSON, converting NumPy scalars and arrays."""

    def convert(value: object) -> object:
        if isinstance(value, (np.generic, np.ndarray)):
            return value.tolist()
        raise TypeError(f"cannot serialise {type(value)}")

    path.write_text(json.dumps(obj, indent=2, default=convert), encoding="utf-8")


def make_output_dirs(out: Path) -> dict[str, Path]:
    """Create and return the output sub-folders."""
    names = ("data", "offline", "experiment", "memos", "figures", "models")
    paths = {name: out / name for name in names}
    for path in paths.values():
        path.mkdir(parents=True, exist_ok=True)
    return paths


def generate_data(
    env: AdEnvironment, settings: config.RunSettings, paths: dict[str, Path]
) -> tuple[LoggedData, dict[str, LoggedData]]:
    """Create the training log and the two held-out evaluation logs."""
    train = env.generate_log(
        settings.n_train, "uniform", config.make_rng("train_log")
    )
    evaluation = {
        "uniform": env.generate_log(
            settings.n_eval, "uniform", config.make_rng("eval_uniform")
        ),
        "biased": env.generate_log(
            settings.n_eval, "biased", config.make_rng("eval_biased")
        ),
    }
    named = {"train_uniform": train} | {
        f"eval_{k}": v for k, v in evaluation.items()
    }
    for name, log in named.items():
        log.to_frame().to_csv(
            paths["data"] / f"{name}_log.csv.gz",
            index=False,
            float_format="%.6f",
            compression={"method": "gzip", "compresslevel": 3, "mtime": 0},
        )
    return train, evaluation


def train_policies(train: LoggedData) -> dict[str, Policy]:
    """Fit every policy, including the retrain used in experiment 2."""
    policies: list[Policy] = [
        RandomPolicy(),
        PopularityPolicy(),
        LogisticCTRPolicy(),
        GBMCTRPolicy(),
        LinUCBPolicy(),
        LogisticCTRPolicy("logistic_refresh", C=config.LOGISTIC_REFRESH_C),
    ]
    out = {}
    for policy in policies:
        start = time.perf_counter()
        policy.fit(train)
        policy.version = f"seed{config.SEED}-n{len(train)}"
        out[policy.name] = policy
        logger.info("Trained %s in %.1fs", policy.name, time.perf_counter() - start)
    return out


def run_offline(
    env: AdEnvironment,
    policies: dict[str, Policy],
    evaluation: dict[str, LoggedData],
    settings: config.RunSettings,
    paths: dict[str, Path],
) -> dict[str, object]:
    """Validate the estimators, then rank the policies."""
    contexts = env.sample_contexts(settings.n_reference, config.make_rng("reference"))
    click_probs = env.click_probabilities(contexts)
    ranked = {k: v for k, v in policies.items() if k != "logistic_refresh"}
    true_values = ope.policy_true_values(ranked, contexts, click_probs)
    logger.info("True policy values: %s", {k: round(v, 4) for k, v in true_values.items()})

    summary = ope.run_validation_study(
        env,
        policies[CONTROL],
        true_values[CONTROL],
        settings,
        config.make_rng("validation"),
    )
    summary.to_csv(paths["offline"] / "validation_results.csv", index=False)
    best = ope.choose_best_estimator(summary)
    logger.info("Best estimator: %s (clip=%s)", *best)

    probs = {
        log_name: {n: p.action_probs(log.X) for n, p in ranked.items()}
        for log_name, log in evaluation.items()
    }
    ranking = ope.rank_policies(
        evaluation,
        probs,
        true_values,
        best,
        CONTROL,
        settings.ranking_bootstrap,
        config.make_rng("ranking"),
    )
    ranking.to_csv(paths["offline"] / "policy_ranking.csv", index=False)

    ope.plot_error_vs_n(summary, paths["figures"] / "estimator_error.png")
    ope.plot_clipping(summary, paths["figures"] / "clipping.png")
    ope.plot_estimated_vs_true(ranking, paths["figures"] / "estimated_vs_true.png")

    # Selection uses the randomised hold-out only, never the true values.
    uniform = ranking[(ranking.log == "uniform") & ranking.policy.isin(CANDIDATES)]
    candidate = str(uniform.loc[uniform.estimate.idxmax(), "policy"])
    logger.info("Selected candidate for A/B test: %s", candidate)
    return {
        "best_estimator": {"name": best[0], "clip": best[1]},
        "true_values": true_values,
        "ranking_agreement": ope.ranking_agreement(ranking),
        "candidate": candidate,
    }


def run_experiments(
    env: AdEnvironment,
    policies: dict[str, Policy],
    candidate: str,
    settings: config.RunSettings,
    paths: dict[str, Path],
) -> dict[str, object]:
    """Power analysis, A/A tests, peeking demo and both A/B tests."""
    out, figures = paths["experiment"], paths["figures"]
    control = policies[CONTROL]

    pilot_rng = config.make_rng("pilot")
    X = env.sample_contexts(settings.n_users, pilot_rng)
    q = ex.per_impression_ctr(control, env, X)
    pilot = ex.run_pilot(q, pilot_rng)
    mde_abs = pilot["mean"] * config.MDE_RELATIVE
    n_per_arm = ex.required_sample_size(pilot["std"], mde_abs)
    logger.info("Required sample size: %d users per arm", n_per_arm)

    curve = ex.power_curve(
        q, pilot, n_per_arm, settings.n_power_sims, config.make_rng("power")
    )
    curve.to_csv(out / "power_curve.csv", index=False)
    empirical = float(curve.loc[curve.is_design_size, "empirical_power"].iloc[0])

    check_rng = config.make_rng("covariate_check")
    pre = env.pre_period_ctr(X, check_rng)
    post = check_rng.binomial(config.IMPRESSIONS_PER_USER, q)
    correlation = float(np.corrcoef(pre, post)[0, 1])
    pd.DataFrame(
        {"pre_period_ctr": pre, "ctr": post / config.IMPRESSIONS_PER_USER}
    ).to_csv(paths["data"] / "pilot_users.csv", index=False)

    power = {
        "pilot": pilot,
        "mde_relative": config.MDE_RELATIVE,
        "mde_absolute": mde_abs,
        "n_per_arm": n_per_arm,
        "empirical_power": empirical,
        "covariate_correlation": correlation,
    }
    write_json(power, out / "power.json")

    p_values, aa = ex.run_aa_tests(
        q, n_per_arm, settings.n_aa_tests, config.make_rng("aa")
    )
    pd.DataFrame({"p_value": p_values}).to_csv(out / "aa_pvalues.csv", index=False)
    write_json(aa, out / "aa_summary.json")
    ex.plot_aa_and_power(p_values, curve, figures / "aa_and_power.png")

    peeking = ex.peeking_demo(
        q, n_per_arm, settings.n_peeking_sims, config.make_rng("peeking")
    )
    peeking.to_csv(out / "peeking.csv", index=False)
    ex.plot_peeking(peeking, figures / "peeking.png")

    experiments = [
        ex.Experiment(
            "experiment_1",
            f"{candidate} vs {CONTROL}",
            f"Serving ads with the {candidate} policy raises per-user CTR over "
            f"the production {CONTROL} policy without reducing ad diversity.",
            control,
            policies[candidate],
        ),
        ex.Experiment(
            "experiment_2",
            f"routine retrain (logistic_refresh) vs {CONTROL}",
            "Retraining the production model with stronger regularisation changes "
            "per-user CTR.",
            control,
            policies["logistic_refresh"],
        ),
    ]
    results = []
    for definition in experiments:
        result, users = ex.run_ab_test(
            definition,
            env,
            n_per_arm,
            settings.experiment_bootstrap,
            config.make_rng(definition.key),
        )
        write_json(result, out / f"{definition.key}.json")
        users.to_csv(out / f"{definition.key}_users.csv", index=False)
        ex.write_decision_memo(result, pilot, paths["memos"] / f"{definition.key}.md")
        results.append(result)
    ex.plot_ab_results(results, figures / "ab_results.png")

    final_peek = peeking[peeking.look == config.N_LOOKS].set_index("method")
    return {
        "power": power,
        "aa": aa,
        "peeking_false_positive_rates": final_peek[
            "cumulative_false_positive_rate"
        ].to_dict(),
        "experiments": results,
    }


def run(settings: config.RunSettings, out: Path, quick: bool) -> dict[str, object]:
    """Execute the pipeline and return the summary written to disk."""
    start = time.perf_counter()
    paths = make_output_dirs(out)
    env = AdEnvironment()

    train, evaluation = generate_data(env, settings, paths)
    write_json(
        {
            "n_train": len(train),
            "n_eval_per_log": settings.n_eval,
            "train_ctr": float(train.rewards.mean()),
            "eval_ctr": {k: float(v.rewards.mean()) for k, v in evaluation.items()},
            "biased_logger_probabilities": env.biased_probs,
        },
        paths["data"] / "data_summary.json",
    )
    policies = train_policies(train)
    offline = run_offline(env, policies, evaluation, settings, paths)
    online = run_experiments(env, policies, offline["candidate"], settings, paths)

    # Deploy the challenger only if its experiment says so.
    shipped = online["experiments"][0]["decision"] == "SHIP"
    deployed = policies[offline["candidate"] if shipped else CONTROL]
    save_policy(deployed, out / config.BEST_POLICY_FILE)
    for name, policy in policies.items():
        save_policy(policy, paths["models"] / f"{name}.joblib")

    summary = {
        "seed": config.SEED,
        "quick_mode": quick,
        "deployed_policy": deployed.name,
        "offline": offline,
        "online": online,
        "runtime_seconds": round(time.perf_counter() - start, 1),
    }
    write_json(summary, out / "summary.json")
    logger.info("Done in %.0fs. Deployed policy: %s", summary["runtime_seconds"], deployed.name)
    return summary


def main() -> None:
    """Command-line entry point."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--quick", action="store_true", help="small, fast smoke run")
    parser.add_argument(
        "--output-dir", type=Path, default=config.OUTPUT_DIR, help="artifact folder"
    )
    args = parser.parse_args()
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s"
    )
    run(config.QUICK if args.quick else config.FULL, args.output_dir, args.quick)


if __name__ == "__main__":
    main()
