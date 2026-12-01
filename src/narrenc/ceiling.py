"""Noise ceilings from inter-subject correlation (ISC)."""
from __future__ import annotations

from itertools import combinations

import numpy as np

from .design import zscore
from .encoding import corr_columns


def _stack(subject_data):
    if len(subject_data) < 3:
        raise ValueError("Need at least 3 subjects")
    n = min(len(s) for s in subject_data)
    return np.stack([s[:n] for s in subject_data])


def loo_isc(subject_data: list[np.ndarray]) -> np.ndarray:
    """Leave-one-out ISC: each subject vs the mean of everyone else (Fisher-z mean).

    Good for finding stimulus-driven parcels. Not a ceiling: the mean of the
    others still contains noise, so it underestimates how well a perfect
    stimulus model could predict one subject.
    """
    data = _stack(subject_data)
    total = data.sum(axis=0)
    zs = []
    for i in range(len(data)):
        r = corr_columns(data[i], (total - data[i]) / (len(data) - 1))
        zs.append(np.arctanh(np.clip(r, -0.999, 0.999)))
    return np.tanh(np.mean(zs, axis=0))


def pairwise_isc(subject_data: list[np.ndarray]) -> np.ndarray:
    data = np.stack([zscore(d) for d in _stack(subject_data)])
    rs = [(data[i] * data[j]).mean(axis=0) for i, j in combinations(range(len(data)), 2)]
    return np.mean(rs, axis=0)


def noise_ceiling(subject_data: list[np.ndarray]) -> np.ndarray:
    """Highest r a perfect stimulus model could reach for a single subject.

    If every subject is y_i = s + e_i (shared signal plus independent noise),
    the mean pairwise ISC equals var(s) / var(y), and the correlation between
    one subject and the true signal s is its square root.
    """
    return np.sqrt(np.clip(pairwise_isc(subject_data), 0, None))
