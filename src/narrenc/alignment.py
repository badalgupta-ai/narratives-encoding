"""Word timing and resampling from stimulus time to fMRI time (TRs)."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd


def load_gentle(path: str | Path) -> pd.DataFrame:
    """Load a Gentle forced-alignment file (align.json) into a word table.

    Words that Gentle could not align get times by linear interpolation
    between their aligned neighbours, so every word keeps its place in the
    language model context.
    """
    with open(path) as f:
        data = json.load(f)
    rows = []
    for w in data["words"]:
        ok = w.get("case") == "success" and "start" in w and "end" in w
        rows.append(
            {
                "word": w.get("word", ""),
                "start": float(w["start"]) if ok else np.nan,
                "end": float(w["end"]) if ok else np.nan,
                "aligned": ok,
            }
        )
    df = pd.DataFrame(rows)
    if df["aligned"].sum() < 2:
        raise ValueError(f"Too few aligned words in {path}")
    idx = np.arange(len(df))
    for col in ("start", "end"):
        known = df[col].notna().to_numpy()
        df[col] = np.interp(idx, idx[known], df.loc[known, col].to_numpy())
    df["mid"] = (df["start"] + df["end"]) / 2
    return df


def tr_times(n_trs: int, tr: float) -> np.ndarray:
    """Centre time (s) of each TR, relative to stimulus onset."""
    return (np.arange(n_trs) + 0.5) * tr


def lanczos_kernel(t: np.ndarray, cutoff: float, window: int = 3) -> np.ndarray:
    t = t * cutoff
    with np.errstate(divide="ignore", invalid="ignore"):
        val = window * np.sin(np.pi * t) * np.sin(np.pi * t / window) / (np.pi**2 * t**2)
    val[t == 0] = 1.0
    val[np.abs(t) > window] = 0.0
    return val


def lanczos_resample(
    values: np.ndarray, old_times: np.ndarray, new_times: np.ndarray, window: int = 3
) -> np.ndarray:
    """Low-pass resample irregular events (e.g. words) onto a regular TR grid.

    A Lanczos-windowed sinc with zeros at multiples of the TR acts as an
    anti-aliasing filter, so word features are not aliased when moved to the
    much slower fMRI sampling rate.
    """
    values = np.asarray(values, dtype=np.float64)
    if values.ndim == 1:
        values = values[:, None]
    dt = float(np.mean(np.diff(new_times)))
    kernel = lanczos_kernel(new_times[:, None] - old_times[None, :], 1.0 / dt, window)
    return kernel @ values


def bin_mean(
    values: np.ndarray, times: np.ndarray, n_trs: int, tr: float
) -> np.ndarray:
    """Average all events falling inside each TR (empty TRs get zeros)."""
    values = np.asarray(values, dtype=np.float64)
    if values.ndim == 1:
        values = values[:, None]
    bins = np.floor(times / tr).astype(int)
    keep = (bins >= 0) & (bins < n_trs)
    out = np.zeros((n_trs, values.shape[1]))
    counts = np.bincount(bins[keep], minlength=n_trs).astype(float)
    np.add.at(out, bins[keep], values[keep])
    nz = counts > 0
    out[nz] /= counts[nz, None]
    return out


def words_to_trs(
    values: np.ndarray, word_times: np.ndarray, n_trs: int, tr: float, method: str = "lanczos"
) -> np.ndarray:
    if method == "lanczos":
        return lanczos_resample(values, word_times, tr_times(n_trs, tr))
    if method == "mean":
        return bin_mean(values, word_times, n_trs, tr)
    raise ValueError(f"Unknown resample method: {method}")
