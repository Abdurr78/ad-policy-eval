"""Streamlit dashboard over the pipeline's artifacts.

Run with::

    streamlit run dashboard.py
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st

import config
from policies import Policy, load_policy

OUT = config.OUTPUT_DIR
FIGURES = OUT / "figures"


def read_json(relative: str) -> dict:
    """Load a JSON artifact."""
    return json.loads((OUT / relative).read_text(encoding="utf-8"))


def show_figure(name: str) -> None:
    """Show a saved figure if it exists."""
    path = FIGURES / name
    if path.exists():
        st.image(str(path))
    else:
        st.info(f"{name} is missing. Run `python run_pipeline.py`.")


@st.cache_resource
def cached_policy(path: str, modified: float) -> Policy:
    """Load the policy, reloading whenever the file changes."""
    return load_policy(Path(path))


def offline_tab(summary: dict) -> None:
    """Estimator comparison and policy ranking."""
    offline = summary["offline"]
    results = pd.read_csv(OUT / "offline" / "validation_results.csv", dtype={"clip": str})
    ranking = pd.read_csv(OUT / "offline" / "policy_ranking.csv")

    st.subheader("Do offline estimates match the truth?")
    best = offline["best_estimator"]
    st.write(
        f"Lowest error at the largest sample size: **{best['name']}** with weight "
        f"clipping **{best['clip']}**."
    )
    left, middle, right = st.columns(3)
    log_name = left.selectbox("Logging policy", ["uniform", "biased"])
    metric = middle.selectbox("Metric", ["rmse", "bias", "variance", "coverage", "ci_width"])
    clip = right.selectbox("Weight clipping", ["none", "100", "50", "20", "10"])
    # The direct method uses no importance weights, so it is stored once.
    mask = (results["log"] == log_name) & (
        (results["clip"] == clip) | (results["estimator"] == "DM")
    )
    selected = results[mask]
    with plt.rc_context(config.PLOT_RC):
        fig, ax = plt.subplots(figsize=(8, 3.4))
        for estimator, group in selected.groupby("estimator", sort=False):
            ax.plot(group["n"], group[metric], "o-", label=estimator,
                    color=config.COLORS[estimator])
        ax.set_xscale("log")
        ax.set_xlabel("logged impressions")
        ax.set_ylabel(metric)
        ax.legend()
        st.pyplot(fig)
        plt.close(fig)
    st.dataframe(selected, hide_index=True)

    st.subheader("Where does clipping help?")
    show_figure("clipping.png")
    st.subheader("Policy ranking against ground truth")
    show_figure("estimated_vs_true.png")
    st.dataframe(ranking, hide_index=True)


def design_tab(summary: dict) -> None:
    """A/A test and power analysis."""
    power, aa = summary["online"]["power"], summary["online"]["aa"]
    st.subheader("Is the test trustworthy and big enough?")
    cols = st.columns(4)
    cols[0].metric("Users per arm", f"{power['n_per_arm']:,}")
    cols[1].metric("Simulated power", f"{power['empirical_power']:.1%}")
    cols[2].metric("A/A false-positive rate", f"{aa['false_positive_rate']:.1%}")
    cols[3].metric("Uniformity test p-value", f"{aa['ks_p_value']:.2f}")
    st.write(
        f"Baseline CTR {power['pilot']['mean']:.4f} (SD {power['pilot']['std']:.4f}). "
        f"Minimum detectable effect {power['mde_relative']:.0%} relative."
    )
    show_figure("aa_and_power.png")
    st.dataframe(pd.read_csv(OUT / "experiment" / "power_curve.csv"), hide_index=True)


def results_tab(summary: dict) -> None:
    """A/B results with confidence intervals and the CUPED effect."""
    st.subheader("What did the experiments show?")
    show_figure("ab_results.png")
    for result in summary["online"]["experiments"]:
        st.markdown(f"#### {result['title']}: {result['decision']}")
        cols = st.columns(3)
        cols[0].metric("Lift (CUPED)", f"{result['cuped']['relative_lift']:+.2%}")
        cols[1].metric("CUPED p-value", f"{result['cuped']['p_value']:.3g}")
        cols[2].metric("Variance removed", f"{result['variance_reduction_pct']:.1f}%")
        rows = []
        for label, key in (("unadjusted", "raw"), ("CUPED", "cuped")):
            low, high = result[key]["welch_ci"]
            rows.append({"analysis": label, "difference": result[key]["difference"],
                         "ci_low": low, "ci_high": high,
                         "p_value": result[key]["p_value"]})
        st.dataframe(pd.DataFrame(rows), hide_index=True)
        st.dataframe(pd.DataFrame(result["guardrails"]), hide_index=True)


def peeking_tab() -> None:
    """Sequential testing demonstration."""
    st.subheader("What happens if we stop as soon as it looks significant?")
    show_figure("peeking.png")
    table = pd.read_csv(OUT / "experiment" / "peeking.csv")
    st.dataframe(
        table.pivot(index="look", columns="method",
                    values="cumulative_false_positive_rate")
    )


def memo_tab() -> None:
    """Rendered decision memos."""
    memos = sorted((OUT / "memos").glob("*.md"))
    if not memos:
        st.info("No memos found. Run `python run_pipeline.py`.")
        return
    choice = st.selectbox("Memo", memos, format_func=lambda p: p.stem.replace("_", " "))
    st.markdown(choice.read_text(encoding="utf-8"))


def recommend_tab() -> None:
    """Interactive recommendations from the deployed policy."""
    path = OUT / config.BEST_POLICY_FILE
    if not path.exists():
        st.info("No saved model. Run `python run_pipeline.py` first.")
        return
    try:
        policy = cached_policy(str(path), path.stat().st_mtime)
    except Exception as exc:
        st.error(f"Could not load the model ({exc}). Re-run the pipeline.")
        return
    st.subheader("Which ads would this user see?")
    st.caption(f"Policy {policy.name}, version {policy.version}")
    if st.button("Pick a random user"):
        draw = np.random.default_rng().standard_normal(config.CONTEXT_DIM)
        for i, value in enumerate(np.clip(draw, -3, 3)):
            st.session_state[f"x{i}"] = float(round(value, 1))
    columns = st.columns(4)
    context = []
    for i in range(config.CONTEXT_DIM):
        st.session_state.setdefault(f"x{i}", 0.0)
        label = "x7 (activity)" if i == config.CONTEXT_DIM - 1 else f"x{i}"
        context.append(columns[i % 4].slider(label, -3.0, 3.0, step=0.1, key=f"x{i}"))
    top_k = st.slider("Number of ads", 1, config.N_ITEMS, 5)
    X = np.array([context])
    scores, probs = policy.scores(X)[0], policy.action_probs(X)[0]
    order = np.argsort(-scores, kind="stable")[:top_k]
    st.dataframe(
        pd.DataFrame({"ad": order, "score": scores[order],
                      "serve probability": probs[order]}),
        hide_index=True,
    )


def main() -> None:
    """Render the dashboard."""
    st.set_page_config(page_title="Ad policy evaluation", layout="wide")
    st.title("Should we replace the ad ranking model?")
    if not (OUT / "summary.json").exists():
        st.warning("No results yet. Run `python run_pipeline.py` first.")
        return
    summary = read_json("summary.json")
    first = summary["online"]["experiments"][0]
    verdict = st.success if first["decision"] == "SHIP" else st.warning
    verdict(
        f"{first['decision']}: {first['treatment_policy']} against "
        f"{first['control_policy']}, CTR lift {first['cuped']['relative_lift']:+.1%} "
        "in a simulated A/B test on synthetic data."
    )
    tabs = st.tabs(["Offline evaluation", "A/A and power", "A/B results",
                    "Peeking", "Decision memos", "Try the policy"])
    with tabs[0]:
        offline_tab(summary)
    with tabs[1]:
        design_tab(summary)
    with tabs[2]:
        results_tab(summary)
    with tabs[3]:
        peeking_tab()
    with tabs[4]:
        memo_tab()
    with tabs[5]:
        recommend_tab()


main()
