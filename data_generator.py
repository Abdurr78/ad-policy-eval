"""Synthetic ad-recommendation environment with a known ground truth.

The click probability of user context ``x`` and ad ``a`` is::

    logit p(x, a) = intercept
                    + item_bias[a]                  (some ads are just better)
                    + x . interaction[a]            (personalisation)
                    + curvature[a] * (x[0]^2 - 1)   (mild nonlinearity)

The last column of ``interaction`` shares a large common value across ads, so
some users click more than others whatever they are shown. That persistent
user-level variation is what makes a pre-experiment covariate (CUPED) useful.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.special import expit, softmax

import config

logger = logging.getLogger(__name__)


@dataclass
class LoggedData:
    """Logged bandit feedback: one row per impression."""

    X: np.ndarray  # (n, d) contexts
    actions: np.ndarray  # (n,) shown ad ids
    rewards: np.ndarray  # (n,) 0/1 clicks
    propensities: np.ndarray  # (n,) probability the logger chose that ad

    def __len__(self) -> int:
        return len(self.actions)

    def to_frame(self) -> pd.DataFrame:
        """Convert the log to a tidy data frame."""
        frame = pd.DataFrame(
            self.X, columns=[f"x{i}" for i in range(self.X.shape[1])]
        )
        frame["action"] = self.actions
        frame["reward"] = self.rewards
        frame["propensity"] = self.propensities
        return frame


class AdEnvironment:
    """Ground-truth click model and data simulator."""

    def __init__(
        self,
        rng: np.random.Generator | None = None,
        n_items: int = config.N_ITEMS,
        dim: int = config.CONTEXT_DIM,
    ) -> None:
        rng = rng if rng is not None else config.make_rng("environment")
        self.n_items = n_items
        self.dim = dim
        self.item_bias = rng.normal(0.0, config.ITEM_BIAS_SD, n_items)
        self.interaction = rng.normal(0.0, config.INTERACTION_SD, (n_items, dim))
        self.interaction[:, -1] = (
            config.ENGAGEMENT_WEIGHT + 0.2 * self.interaction[:, -1]
        )
        self.curvature = rng.normal(0.0, config.NONLINEAR_SD, n_items)

        # Biased logger: a softmax over a noisy estimate of item popularity.
        contexts = rng.standard_normal((20_000, dim))
        popularity = self.click_probabilities(contexts).mean(axis=0)
        noisy = popularity + rng.normal(0.0, config.BIASED_NOISE_SD, n_items)
        self.biased_probs = softmax(noisy / config.BIASED_TEMPERATURE)

    # ----------------------------------------------------------------- truth
    def click_probabilities(self, X: np.ndarray) -> np.ndarray:
        """Return the true click-probability matrix of shape ``(n, K)``."""
        X = np.atleast_2d(np.asarray(X, dtype=float))
        if X.shape[1] != self.dim:
            raise ValueError(f"expected {self.dim} features, got {X.shape[1]}")
        logits = (
            config.INTERCEPT
            + self.item_bias
            + X @ self.interaction.T
            + np.outer(X[:, 0] ** 2 - 1.0, self.curvature)
        )
        return expit(logits)

    # ------------------------------------------------------------ simulation
    def sample_contexts(self, n: int, rng: np.random.Generator) -> np.ndarray:
        """Draw ``n`` standard-normal user contexts."""
        return rng.standard_normal((n, self.dim))

    def logging_probabilities(self, n: int, policy: str) -> np.ndarray:
        """Action probabilities ``(n, K)`` of the ``uniform`` or ``biased`` logger."""
        if policy == "uniform":
            row = np.full(self.n_items, 1.0 / self.n_items)
        elif policy == "biased":
            row = self.biased_probs
        else:
            raise ValueError(f"unknown logging policy: {policy!r}")
        return np.tile(row, (n, 1))

    def generate_log(
        self, n: int, policy: str, rng: np.random.Generator
    ) -> LoggedData:
        """Simulate ``n`` impressions under a logging policy."""
        X = self.sample_contexts(n, rng)
        probs = self.logging_probabilities(n, policy)
        actions = sample_actions(probs, rng)
        rows = np.arange(n)
        clicks = rng.random(n) < self.click_probabilities(X)[rows, actions]
        return LoggedData(X, actions, clicks.astype(np.int8), probs[rows, actions])

    def pre_period_ctr(
        self, X: np.ndarray, rng: np.random.Generator
    ) -> np.ndarray:
        """Simulate each user's click rate before the experiment (CUPED covariate).

        Pre-period ads are assumed to be served uniformly at random, so the
        covariate depends only on the user's latent average click propensity and
        cannot be affected by the experiment's treatment.
        """
        latent = self.click_probabilities(X).mean(axis=1)
        clicks = rng.binomial(config.PRE_PERIOD_IMPRESSIONS, latent)
        return clicks / config.PRE_PERIOD_IMPRESSIONS


def sample_actions(probs: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Draw one action per row of an ``(n, K)`` probability matrix."""
    cumulative = np.cumsum(probs, axis=1)
    draws = rng.random((len(probs), 1)) * cumulative[:, -1:]
    return np.minimum((cumulative < draws).sum(axis=1), probs.shape[1] - 1)


def true_policy_value(action_probs: np.ndarray, click_probs: np.ndarray) -> float:
    """Exact expected CTR of a policy over the contexts behind the two matrices."""
    if action_probs.shape != click_probs.shape:
        raise ValueError("action_probs and click_probs must have the same shape")
    return float(np.mean(np.sum(action_probs * click_probs, axis=1)))
