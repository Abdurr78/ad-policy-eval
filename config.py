"""Every constant used by the project.

Size-dependent settings live in :class:`RunSettings` so that ``--quick`` can swap
them in one place. All randomness derives from :data:`SEED` through
:func:`make_rng`, which gives each pipeline stage an independent, reproducible
random stream.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

import numpy as np

# --------------------------------------------------------------------------- #
# Reproducibility
# --------------------------------------------------------------------------- #
SEED: int = 42

# One id per independent random stream. Adding a stage never changes the others.
STREAMS: dict[str, int] = {
    "environment": 1,
    "train_log": 2,
    "eval_uniform": 3,
    "eval_biased": 4,
    "reference": 5,
    "policy": 6,
    "validation": 7,
    "ranking": 8,
    "pilot": 9,
    "power": 10,
    "aa": 11,
    "peeking": 12,
    "experiment_1": 13,
    "experiment_2": 14,
    "covariate_check": 15,
}


def make_rng(stream: str) -> np.random.Generator:
    """Return the seeded random generator for a named pipeline stage."""
    return np.random.default_rng([SEED, STREAMS[stream]])


# --------------------------------------------------------------------------- #
# Simulated world
# --------------------------------------------------------------------------- #
N_ITEMS: int = 20  # K: number of ads
CONTEXT_DIM: int = 8  # d: user context dimension

INTERCEPT: float = -2.4  # sets the overall click rate
ITEM_BIAS_SD: float = 0.35
INTERACTION_SD: float = 0.30  # personalisation strength
ENGAGEMENT_WEIGHT: float = 0.80  # shared weight of the last feature (user activity)
NONLINEAR_SD: float = 0.70  # item-specific curvature in the first feature

BIASED_NOISE_SD: float = 0.02  # noise added to item popularity
BIASED_TEMPERATURE: float = 0.035  # lower means a more skewed logging policy

# --------------------------------------------------------------------------- #
# Policies
# --------------------------------------------------------------------------- #
EPSILON: float = 0.10  # exploration rate of every learned policy
LOGISTIC_C: float = 1.0
LOGISTIC_REFRESH_C: float = 0.30  # "routine retrain" used in experiment 2
GBM_PARAMS: dict[str, float | int] = {
    "learning_rate": 0.1,
    "max_iter": 200,
    "max_leaf_nodes": 31,
    "min_samples_leaf": 100,
    "l2_regularization": 1.0,
}
LINUCB_ALPHA: float = 0.5
LINUCB_RIDGE: float = 1.0
PREDICT_CHUNK: int = 20_000  # contexts per prediction batch

# --------------------------------------------------------------------------- #
# Offline evaluation
# --------------------------------------------------------------------------- #
CROSS_FIT_FOLDS: int = 2
REWARD_MODEL_RIDGE: float = 5.0
CLIP_THRESHOLDS: tuple[float, ...] = (float("inf"), 100.0, 50.0, 20.0, 10.0)
CI_LEVEL: float = 0.95

# --------------------------------------------------------------------------- #
# Experimentation
# --------------------------------------------------------------------------- #
ALPHA: float = 0.05
POWER: float = 0.80
IMPRESSIONS_PER_USER: int = 5
PRE_PERIOD_IMPRESSIONS: int = 20
MDE_RELATIVE: float = 0.05  # smallest lift worth shipping (5% of baseline CTR)
ENROLMENT_BUFFER: float = 1.02  # hash splits are not exactly 50/50
SRM_ALPHA: float = 0.001
N_LOOKS: int = 10

# Guardrails, relative to the control arm.
MAX_ENTROPY_DROP_PCT: float = 10.0  # relative drop in item entropy
MAX_TOP_SHARE_INCREASE: float = 0.10  # absolute increase in the top item's share


@dataclass(frozen=True)
class RunSettings:
    """Sample sizes and repetition counts for one pipeline run."""

    n_users: int  # pilot population
    n_train: int  # uniform log used to train policies
    n_eval: int  # held-out logs used to rank policies
    n_reference: int  # contexts used to compute true policy values
    validation_sizes: tuple[int, ...]
    validation_reps: int
    validation_bootstrap: int
    ranking_bootstrap: int
    experiment_bootstrap: int
    n_aa_tests: int
    n_power_sims: int
    n_peeking_sims: int


FULL = RunSettings(
    n_users=20_000,
    n_train=120_000,
    n_eval=100_000,
    n_reference=100_000,
    validation_sizes=(1_000, 5_000, 20_000, 50_000),
    validation_reps=200,
    validation_bootstrap=200,
    ranking_bootstrap=500,
    experiment_bootstrap=5_000,
    n_aa_tests=2_000,
    n_power_sims=2_000,
    n_peeking_sims=5_000,
)

QUICK = RunSettings(
    n_users=5_000,
    n_train=30_000,
    n_eval=20_000,
    n_reference=20_000,
    validation_sizes=(1_000, 5_000),
    validation_reps=30,
    validation_bootstrap=100,
    ranking_bootstrap=100,
    experiment_bootstrap=1_000,
    n_aa_tests=1_000,
    n_power_sims=500,
    n_peeking_sims=1_000,
)

# --------------------------------------------------------------------------- #
# Plotting
# --------------------------------------------------------------------------- #
COLORS: dict[str, str] = {
    "DM": "#7a6fb0",
    "IPW": "#d1495b",
    "SNIPW": "#e09f3e",
    "DR": "#00798c",
    "control": "#8d99ae",
    "treatment": "#00798c",
    "bad": "#d1495b",
}
PLOT_RC: dict[str, object] = {
    "figure.dpi": 140,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "grid.alpha": 0.25,
    "font.size": 9,
    "axes.titlesize": 10,
    "legend.frameon": False,
}

# --------------------------------------------------------------------------- #
# Paths
# --------------------------------------------------------------------------- #
PROJECT_DIR: Path = Path(__file__).resolve().parent
OUTPUT_DIR: Path = Path(os.environ.get("ADREC_OUTPUT_DIR", PROJECT_DIR / "outputs"))
BEST_POLICY_FILE: str = "models/best_policy.joblib"
