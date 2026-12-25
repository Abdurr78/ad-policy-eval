"""Ad-serving policies behind one interface.

Every policy scores each ad for each context and turns the scores into a
stochastic ``(n, K)`` probability matrix (epsilon-greedy), so that importance
weights are always well defined.
"""

from __future__ import annotations

import logging
from abc import ABC, abstractmethod
from pathlib import Path

import joblib
import numpy as np
from scipy.special import expit
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression

import config
from data_generator import LoggedData

logger = logging.getLogger(__name__)


class Policy(ABC):
    """Base class: subclasses implement :meth:`scores` and optionally :meth:`fit`."""

    def __init__(
        self,
        name: str,
        epsilon: float = config.EPSILON,
        n_items: int = config.N_ITEMS,
        dim: int = config.CONTEXT_DIM,
    ) -> None:
        if not 0.0 <= epsilon <= 1.0:
            raise ValueError("epsilon must be between 0 and 1")
        self.name = name
        self.epsilon = epsilon
        self.n_items = n_items
        self.dim = dim
        self.version = "untrained"

    def fit(self, log: LoggedData) -> "Policy":
        """Learn from logged data. The default has nothing to learn."""
        return self

    @abstractmethod
    def scores(self, X: np.ndarray) -> np.ndarray:
        """Return an ``(n, K)`` matrix of ranking scores (higher is better)."""

    def action_probs(self, X: np.ndarray) -> np.ndarray:
        """Return the ``(n, K)`` epsilon-greedy action-probability matrix."""
        scores = self.scores(self._check(X))
        probs = np.full(scores.shape, self.epsilon / self.n_items)
        probs[np.arange(len(scores)), scores.argmax(axis=1)] += 1.0 - self.epsilon
        return probs

    def _check(self, X: np.ndarray) -> np.ndarray:
        X = np.atleast_2d(np.asarray(X, dtype=float))
        if X.shape[1] != self.dim:
            raise ValueError(f"expected {self.dim} features, got {X.shape[1]}")
        if not np.isfinite(X).all():
            raise ValueError("context contains NaN or infinite values")
        return X


class RandomPolicy(Policy):
    """Shows every ad with equal probability."""

    def __init__(self, name: str = "random", **kwargs) -> None:
        super().__init__(name, **kwargs)

    def scores(self, X: np.ndarray) -> np.ndarray:
        return np.zeros((len(self._check(X)), self.n_items))

    def action_probs(self, X: np.ndarray) -> np.ndarray:
        return np.full((len(self._check(X)), self.n_items), 1.0 / self.n_items)


class PopularityPolicy(Policy):
    """Epsilon-greedy on each ad's global click rate, ignoring context."""

    def __init__(self, name: str = "popularity", **kwargs) -> None:
        super().__init__(name, **kwargs)
        self.item_ctr: np.ndarray | None = None

    def fit(self, log: LoggedData) -> "PopularityPolicy":
        # Self-normalised inverse-propensity weighting keeps the estimate
        # unbiased-in-the-limit even when the log did not serve ads uniformly.
        weights = 1.0 / log.propensities
        clicks = np.bincount(log.actions, weights * log.rewards, self.n_items)
        shown = np.bincount(log.actions, weights, self.n_items)
        self.item_ctr = clicks / np.maximum(shown, 1e-12)
        return self

    def scores(self, X: np.ndarray) -> np.ndarray:
        if self.item_ctr is None:
            raise RuntimeError("PopularityPolicy is not fitted")
        return np.tile(self.item_ctr, (len(self._check(X)), 1))


class LogisticCTRPolicy(Policy):
    """Logistic regression on context, one-hot ad and ad-context interactions."""

    def __init__(
        self, name: str = "logistic", C: float = config.LOGISTIC_C, **kwargs
    ) -> None:
        super().__init__(name, **kwargs)
        self.C = C
        self.model: LogisticRegression | None = None

    def _features(self, X: np.ndarray, actions: np.ndarray) -> np.ndarray:
        onehot = np.eye(self.n_items)[actions]
        cross = (onehot[:, :, None] * X[:, None, :]).reshape(len(X), -1)
        return np.hstack([X, onehot, cross])

    def fit(self, log: LoggedData) -> "LogisticCTRPolicy":
        model = LogisticRegression(C=self.C, max_iter=500)
        model.fit(self._features(log.X, log.actions), log.rewards)
        self.model = model
        return self

    def scores(self, X: np.ndarray) -> np.ndarray:
        """Predicted CTR, computed directly from coefficients for speed."""
        if self.model is None:
            raise RuntimeError("LogisticCTRPolicy is not fitted")
        X = self._check(X)
        coef = self.model.coef_.ravel()
        d, k = self.dim, self.n_items
        shared, item = coef[:d], coef[d : d + k]
        cross = coef[d + k :].reshape(k, d)
        logits = self.model.intercept_[0] + item + X @ (cross + shared).T
        return expit(logits)


class GBMCTRPolicy(Policy):
    """Gradient-boosted trees with the ad id as a categorical feature."""

    def __init__(self, name: str = "gbm", **kwargs) -> None:
        super().__init__(name, **kwargs)
        self.model: HistGradientBoostingClassifier | None = None

    def fit(self, log: LoggedData) -> "GBMCTRPolicy":
        model = HistGradientBoostingClassifier(
            categorical_features=[self.dim],
            early_stopping=True,
            validation_fraction=0.1,
            n_iter_no_change=20,
            random_state=config.SEED,
            **config.GBM_PARAMS,
        )
        model.fit(np.column_stack([log.X, log.actions]), log.rewards)
        self.model = model
        return self

    def scores(self, X: np.ndarray) -> np.ndarray:
        """Predicted CTR of every (context, ad) pair, evaluated in chunks."""
        if self.model is None:
            raise RuntimeError("GBMCTRPolicy is not fitted")
        X = self._check(X)
        out = np.empty((len(X), self.n_items))
        items = np.arange(self.n_items)
        for start in range(0, len(X), config.PREDICT_CHUNK):
            chunk = X[start : start + config.PREDICT_CHUNK]
            features = np.column_stack(
                [np.repeat(chunk, self.n_items, axis=0), np.tile(items, len(chunk))]
            )
            preds = self.model.predict_proba(features)[:, 1]
            out[start : start + len(chunk)] = preds.reshape(len(chunk), self.n_items)
        return out


class LinUCBPolicy(Policy):
    """Disjoint LinUCB trained by replay, served epsilon-greedy on UCB scores."""

    def __init__(
        self,
        name: str = "linucb",
        alpha: float = config.LINUCB_ALPHA,
        ridge: float = config.LINUCB_RIDGE,
        **kwargs,
    ) -> None:
        super().__init__(name, **kwargs)
        self.alpha = alpha
        self.ridge = ridge
        self.theta: np.ndarray | None = None
        self.a_inv: np.ndarray | None = None
        self.n_accepted = 0

    def fit(self, log: LoggedData) -> "LinUCBPolicy":
        """Replay method (Li et al., 2011): learn only from matching events.

        The replay argument requires uniformly random logging, so other logs are
        rejected.
        """
        if not np.allclose(log.propensities, 1.0 / self.n_items):
            raise ValueError("LinUCB replay requires a uniform-random log")
        Z = np.column_stack([np.ones(len(log)), log.X])
        p = Z.shape[1]
        a_inv = np.tile(np.eye(p) / self.ridge, (self.n_items, 1, 1))
        b = np.zeros((self.n_items, p))
        theta = np.zeros((self.n_items, p))
        accepted = 0
        for z, action, reward in zip(Z, log.actions, log.rewards):
            width = np.sqrt((a_inv @ z) @ z)
            if np.argmax(theta @ z + self.alpha * width) != action:
                continue
            accepted += 1
            # Sherman-Morrison rank-one update of the inverse design matrix.
            az = a_inv[action] @ z
            a_inv[action] -= np.outer(az, az) / (1.0 + z @ az)
            b[action] += reward * z
            theta[action] = a_inv[action] @ b[action]
        self.theta, self.a_inv, self.n_accepted = theta, a_inv, accepted
        logger.info("LinUCB replay accepted %d of %d events", accepted, len(log))
        return self

    def scores(self, X: np.ndarray) -> np.ndarray:
        if self.theta is None or self.a_inv is None:
            raise RuntimeError("LinUCBPolicy is not fitted")
        X = self._check(X)
        Z = np.column_stack([np.ones(len(X)), X])
        variance = np.stack(
            [np.einsum("ij,ij->i", Z @ inv, Z) for inv in self.a_inv], axis=1
        )
        return Z @ self.theta.T + self.alpha * np.sqrt(np.maximum(variance, 0.0))


def save_policy(policy: Policy, path: Path | str) -> None:
    """Persist a trained policy with joblib."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(policy, path, compress=3)


def load_policy(path: Path | str) -> Policy:
    """Load a policy saved by :func:`save_policy`.

    Only load files you created yourself: joblib files can execute code.
    """
    policy = joblib.load(Path(path))
    if not isinstance(policy, Policy):
        raise TypeError(f"{path} does not contain a Policy")
    return policy
