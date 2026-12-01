"""Design-matrix helpers: z-scoring and finite impulse response (FIR) delays."""
from __future__ import annotations

import numpy as np


def zscore(x: np.ndarray, axis: int = 0) -> np.ndarray:
    x = np.asarray(x, dtype=np.float64)
    mu = x.mean(axis=axis, keepdims=True)
    sd = x.std(axis=axis, keepdims=True)
    sd[sd == 0] = 1.0
    return (x - mu) / sd


def make_delayed(x: np.ndarray, delays: list[int]) -> np.ndarray:
    """Stack time-shifted copies of x so a linear model can learn the HRF shape.

    A delay of d means the feature at TR t predicts the brain at TR t + d.
    Shifted-in rows are zero (no wrap-around).
    """
    x = np.asarray(x, dtype=np.float64)
    n, p = x.shape
    out = np.zeros((n, p * len(delays)))
    for i, d in enumerate(delays):
        block = np.zeros_like(x)
        if d > 0:
            block[d:] = x[:-d]
        elif d < 0:
            block[:d] = x[-d:]
        else:
            block = x
        out[:, i * p : (i + 1) * p] = block
    return out


def trim(x: np.ndarray, start: int, end: int) -> np.ndarray:
    stop = x.shape[0] - end if end > 0 else x.shape[0]
    return x[start:stop]
