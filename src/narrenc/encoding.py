"""Ridge encoding models with leave-one-story-out cross-validation."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .design import make_delayed, trim, zscore


def corr_columns(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Pearson r between matching columns of a and b."""
    a = zscore(a)
    b = zscore(b)
    return (a * b).mean(axis=0)


def r2_columns(y: np.ndarray, pred: np.ndarray) -> np.ndarray:
    y = zscore(y)
    ss_res = ((y - pred) ** 2).sum(axis=0)
    ss_tot = (y**2).sum(axis=0)
    return 1.0 - ss_res / ss_tot


class RidgeSVD:
    """Ridge regression for many targets and many alphas from one SVD."""

    def __init__(self, x: np.ndarray, y: np.ndarray):
        u, s, vt = np.linalg.svd(x, full_matrices=False)
        keep = s > s.max() * 1e-10
        self.u, self.s, self.vt = u[:, keep], s[keep], vt[keep]
        self.uty = self.u.T @ y

    def predict(self, x_test: np.ndarray, alpha: float) -> np.ndarray:
        d = self.s / (self.s**2 + alpha)
        return (x_test @ self.vt.T) @ (d[:, None] * self.uty)

    def predict_per_target(self, x_test: np.ndarray, alphas: np.ndarray) -> np.ndarray:
        """Predict each target column with its own alpha."""
        xv = x_test @ self.vt.T
        out = np.empty((x_test.shape[0], self.uty.shape[1]))
        for a in np.unique(alphas):
            cols = np.where(alphas == a)[0]
            d = self.s / (self.s**2 + a)
            out[:, cols] = xv @ (d[:, None] * self.uty[:, cols])
        return out


@dataclass
class Prepared:
    """Features and brain data for one story, delayed, trimmed and z-scored."""

    x: np.ndarray
    y: np.ndarray


def prepare(x_tr: np.ndarray, y: np.ndarray, delays, trim_start: int, trim_end: int) -> Prepared:
    n = min(len(x_tr), len(y))
    xd = make_delayed(zscore(x_tr[:n]), delays)
    xd = trim(xd, trim_start, trim_end)
    yy = trim(np.asarray(y[:n], dtype=np.float64), trim_start, trim_end)
    return Prepared(zscore(xd), zscore(yy))


def _stack(items: list[Prepared]):
    return np.vstack([p.x for p in items]), np.vstack([p.y for p in items])


def select_alphas(train: list[Prepared], alphas: np.ndarray) -> np.ndarray:
    """Pick one alpha per target with inner leave-one-story-out CV."""
    n_targets = train[0].y.shape[1]
    if len(train) < 2:
        return np.full(n_targets, float(np.median(alphas)))
    score = np.zeros((len(alphas), n_targets))
    for i in range(len(train)):
        inner = [p for j, p in enumerate(train) if j != i]
        x, y = _stack(inner)
        model = RidgeSVD(x, y)
        for k, a in enumerate(alphas):
            score[k] += corr_columns(train[i].y, model.predict(train[i].x, a))
    return alphas[np.argmax(score, axis=0)]


def loso_predict(stories: dict[str, Prepared], alphas: np.ndarray):
    """Leave-one-story-out: train on all other stories, predict the held-out one.

    Returns per-story predictions, per-story r, and the chosen alphas.
    """
    names = list(stories)
    preds, rs, chosen = {}, {}, {}
    for held in names:
        train = [stories[n] for n in names if n != held]
        best = select_alphas(train, alphas)
        x, y = _stack(train)
        model = RidgeSVD(x, y)
        p = model.predict_per_target(stories[held].x, best)
        preds[held] = p
        rs[held] = corr_columns(stories[held].y, p)
        chosen[held] = best
    return preds, rs, chosen


def mean_r(rs: dict[str, np.ndarray]) -> np.ndarray:
    """Fisher-z average of r across held-out stories."""
    z = np.mean([np.arctanh(np.clip(r, -0.999, 0.999)) for r in rs.values()], axis=0)
    return np.tanh(z)


def circular_shift_pvalues(
    y: np.ndarray, pred: np.ndarray, n_perm: int = 1000, min_shift: int = 20, seed: int = 0
) -> tuple[np.ndarray, np.ndarray]:
    """One-sided p-values for r against a circular-shift null.

    Shifting the prediction in time keeps its autocorrelation but breaks its
    alignment with the brain, which is a fairer null than shuffling TRs.
    """
    rng = np.random.default_rng(seed)
    n = y.shape[0]
    yz, pz = zscore(y), zscore(pred)
    observed = (yz * pz).mean(axis=0)
    hi = max(min_shift + 1, n - min_shift)
    exceed = np.zeros(y.shape[1])
    for _ in range(n_perm):
        s = rng.integers(min_shift, hi)
        exceed += (yz * np.roll(pz, s, axis=0)).mean(axis=0) >= observed
    p = (exceed + 1) / (n_perm + 1)
    return observed, p


def fdr_bh(p: np.ndarray, q: float = 0.05) -> np.ndarray:
    """Benjamini-Hochberg FDR. Returns a boolean mask of significant tests."""
    p = np.asarray(p)
    order = np.argsort(p)
    ranked = p[order] * len(p) / (np.arange(len(p)) + 1)
    ranked = np.minimum.accumulate(ranked[::-1])[::-1]
    sig = np.zeros(len(p), dtype=bool)
    sig[order] = ranked <= q
    return sig


def variance_partition(r2_a: np.ndarray, r2_b: np.ndarray, r2_ab: np.ndarray) -> dict:
    """Split explained variance of a joint model into unique and shared parts."""
    return {
        "unique_a": r2_ab - r2_b,
        "unique_b": r2_ab - r2_a,
        "shared": r2_a + r2_b - r2_ab,
    }
