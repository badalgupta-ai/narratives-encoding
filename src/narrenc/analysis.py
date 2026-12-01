"""The full set of analyses, written against plain dicts so real and synthetic
data go through exactly the same code.

brain:    {story: {subject: (T, P) array}}
features: {feature_set: {story: (T, F) array}}
"""
from __future__ import annotations

import json
import logging
from pathlib import Path

import numpy as np
import pandas as pd

from .ceiling import loo_isc, noise_ceiling
from .design import make_delayed, trim, zscore
from .encoding import (
    RidgeSVD,
    circular_shift_pvalues,
    corr_columns,
    fdr_bh,
    loso_predict,
    mean_r,
    prepare,
    r2_columns,
    variance_partition,
)

log = logging.getLogger(__name__)


def group_mean(brain: dict) -> dict[str, np.ndarray]:
    return {s: np.mean(list(subs.values()), axis=0) for s, subs in brain.items()}


def combine_sets(features: dict, names: list[str]) -> dict[str, np.ndarray]:
    """Concatenate feature sets, scaling each block by 1/sqrt(width) so a wide
    block (768-d GPT-2) does not swamp a narrow one (word rate) under one
    shared ridge penalty."""
    stories = features[names[0]].keys()
    out = {}
    for s in stories:
        blocks = []
        for n in names:
            b = zscore(features[n][s])
            blocks.append(b / np.sqrt(b.shape[1]))
        n_min = min(len(b) for b in blocks)
        out[s] = np.hstack([b[:n_min] for b in blocks])
    return out


def fit_set(feat: dict, ybar: dict, cfg: dict, alphas: np.ndarray, checkpoint: Path | None = None):
    """Leave-one-story-out fit for one feature set. If `checkpoint` is given,
    results are saved there and reloaded on the next run, so a long analysis
    can resume after an interruption."""
    t0, t1 = cfg["trim_trs"]["start"], cfg["trim_trs"]["end"]
    prepped = {s: prepare(feat[s], ybar[s], cfg["delays"], t0, t1) for s in ybar}
    if checkpoint is not None and checkpoint.exists():
        z = np.load(checkpoint)
        names = list(ybar)
        preds = {s: z[f"pred__{s}"] for s in names}
        rs = {s: z[f"r__{s}"] for s in names}
        chosen = {s: z[f"alpha__{s}"] for s in names}
        return prepped, preds, rs, chosen
    preds, rs, chosen = loso_predict(prepped, alphas)
    if checkpoint is not None:
        checkpoint.parent.mkdir(parents=True, exist_ok=True)
        arrays = {}
        for s in preds:
            arrays[f"pred__{s}"], arrays[f"r__{s}"], arrays[f"alpha__{s}"] = preds[s], rs[s], chosen[s]
        tmp = checkpoint.with_name(checkpoint.stem + ".tmp.npz")
        np.savez(tmp, **arrays)
        tmp.rename(checkpoint)
    return prepped, preds, rs, chosen


def heldout_r2(prepped, preds) -> np.ndarray:
    y = np.vstack([prepped[s].y for s in preds])
    p = np.vstack([preds[s] for s in preds])
    return r2_columns(y, p)


def text_layer_names(features: dict) -> list[str]:
    names = [n for n in features if n.startswith("text_L")]
    return sorted(names, key=lambda n: int(n.split("L")[-1]))


def run_all(brain: dict, features: dict, labels: list[str], networks: list[str],
            cfg: dict, alphas: np.ndarray, out_dir: str | Path) -> dict:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    stories = [s for s in brain if len(brain[s]) >= 3]
    if len(stories) < 2:
        raise ValueError("Need at least 2 stories with 3+ subjects each")
    brain = {s: brain[s] for s in stories}
    ybar = group_mean(brain)
    P = len(labels)
    res: dict = {"labels": labels, "networks": networks, "stories": stories}
    ck = out_dir / "checkpoints"
    import hashlib
    tag = hashlib.md5(json.dumps([sorted(stories), {k: cfg[k] for k in
                      ("delays", "trim_trs", "alphas", "stimulus_onset_s")},
                      {s: sorted(brain[s]) for s in stories}], sort_keys=True).encode()).hexdigest()[:8]

    # 1. Layer sweep ---------------------------------------------------------
    layers = text_layer_names(features)
    r_layers = np.zeros((len(layers), P))
    fits = {}
    for i, name in enumerate(layers):
        prepped, preds, rs, chosen = fit_set(features[name], ybar, cfg, alphas,
                                             ck / f"{tag}_{name}.npz")
        r_layers[i] = mean_r(rs)
        fits[name] = (prepped, preds, rs, chosen)
        log.info("%s: mean r = %.3f, max r = %.3f", name, r_layers[i].mean(), r_layers[i].max())
    res["layer_names"] = layers
    res["r_layers"] = r_layers

    if cfg["semantic_layer"] == "auto":
        top = r_layers.max(axis=0) >= np.quantile(r_layers.max(axis=0), 0.9)
        best_i = int(np.argmax(r_layers[:, top].mean(axis=1)))
    else:
        best_i = layers.index(f"text_L{int(cfg['semantic_layer'])}")
    best_name = layers[best_i]
    res["best_layer"] = best_name
    res["best_layer_per_parcel"] = np.argmax(r_layers, axis=0)

    # 2. Significance of the best-layer model --------------------------------
    prepped, preds, rs, chosen = fits[best_name]
    y_all = np.vstack([prepped[s].y for s in stories])
    p_all = np.vstack([preds[s] for s in stories])
    r_obs, pvals = circular_shift_pvalues(y_all, p_all, cfg["n_permutations"], seed=cfg["seed"])
    sig = fdr_bh(pvals, cfg["fdr_q"])
    res["r_best"] = mean_r(rs)
    res["p_best"] = pvals
    res["sig_best"] = sig

    # 3. Modality comparison + variance partitioning -------------------------
    sets = {"baseline": ["baseline"], "semantic": [best_name]}
    if "audio" in features:
        sets["audio"] = ["audio"]
        sets["semantic+audio"] = [best_name, "audio"]
    sets["all"] = list(dict.fromkeys(["baseline", best_name] + (["audio"] if "audio" in features else [])))
    r2 = {}
    r_sets = {}
    for label, names in sets.items():
        feat = features[names[0]] if len(names) == 1 else combine_sets(features, names)
        pp, pr, rr, _ = fit_set(feat, ybar, cfg, alphas,
                                ck / f"{tag}_set-{'+'.join(names)}.npz")
        r_sets[label] = mean_r(rr)
        # Signed squared held-out correlation. Raw held-out R^2 is not used:
        # ridge shrinks predictions, which pushes R^2 below zero even where
        # the correlation is clearly positive, and breaks the partitioning.
        r2[label] = r_sets[label] * np.abs(r_sets[label])
    res["modality_r"] = r_sets
    res["modality_r2"] = r2
    if "audio" in sets:
        res["partition"] = variance_partition(r2["semantic"], r2["audio"], r2["semantic+audio"])

    # 4. Held-out subject AND held-out story, vs the noise ceiling -----------
    t0, t1 = cfg["trim_trs"]["start"], cfg["trim_trs"]["end"]
    feat = features[best_name]
    r_ind, ceil = [], []
    for held in stories:
        subs = list(brain[held])
        ceil_story = noise_ceiling([trim(brain[held][s], t0, t1) for s in subs])
        ceil.append(ceil_story)
        train_stories = [s for s in stories if s != held]
        for sub in subs[: cfg["max_crosssubject_per_story"]]:
            xs, ys = [], []
            for s in train_stories:
                others = [v for k, v in brain[s].items() if k != sub]
                pp = prepare(feat[s], np.mean(others, axis=0), cfg["delays"], t0, t1)
                xs.append(pp.x)
                ys.append(pp.y)
            model = RidgeSVD(np.vstack(xs), np.vstack(ys))
            test = prepare(feat[held], brain[held][sub], cfg["delays"], t0, t1)
            pred = model.predict_per_target(test.x, chosen[held])
            r_ind.append(corr_columns(test.y, pred))
    r_ind = np.tanh(np.mean(np.arctanh(np.clip(r_ind, -0.999, 0.999)), axis=0))
    ceil = np.mean(ceil, axis=0)
    res["r_individual"] = r_ind
    res["ceiling"] = ceil
    ok = ceil > 0.1
    frac = np.full(P, np.nan)
    frac[ok] = r_ind[ok] / ceil[ok]
    res["fraction_of_ceiling"] = frac

    save(res, out_dir)
    return res


def save(res: dict, out_dir: Path) -> None:
    arrays = {k: v for k, v in res.items() if isinstance(v, np.ndarray)}
    for k in ("modality_r", "modality_r2", "partition"):
        for sub, v in res.get(k, {}).items():
            arrays[f"{k}__{sub}"] = v
    np.savez_compressed(out_dir / "results.npz", **arrays)

    table = pd.DataFrame({
        "parcel": res["labels"],
        "network": res["networks"],
        "r_best_layer": res["r_best"],
        "p": res["p_best"],
        "significant_fdr": res["sig_best"],
        "preferred_layer": [res["layer_names"][i] for i in res["best_layer_per_parcel"]],
        "r_heldout_subject": res["r_individual"],
        "noise_ceiling": res["ceiling"],
        "fraction_of_ceiling": res["fraction_of_ceiling"],
    })
    table.to_csv(out_dir / "parcels.csv", index=False)

    sig = res["sig_best"]
    summary = {
        "stories": res["stories"],
        "best_layer": res["best_layer"],
        "n_parcels": len(res["labels"]),
        "n_significant_fdr": int(sig.sum()),
        "max_r": float(res["r_best"].max()),
        "mean_r_significant": float(res["r_best"][sig].mean()) if sig.any() else None,
        "median_fraction_of_ceiling_significant": (
            float(np.nanmedian(res["fraction_of_ceiling"][sig])) if sig.any() else None),
        "modality_mean_r_significant": {
            k: float(v[sig].mean()) if sig.any() else None for k, v in res["modality_r"].items()
        },
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2))


def check_alignment(brain: dict, features: dict, tr: float, max_lag: int = 20) -> pd.DataFrame:
    """Sanity-check the stimulus onset for each story.

    Correlates word rate with the group-mean signal of the 20 parcels with the
    highest ISC at every lag. With correct timing the peak should land at about
    +3 to +4 TRs (the hemodynamic delay, ~4.5-6 s). A peak far from that means
    the onset is off by (peak - 3) TRs.
    """
    rows = []
    for story, subs in brain.items():
        data = list(subs.values())
        isc = loo_isc(data)
        top = np.argsort(isc)[-20:]
        sig = zscore(np.mean(data, axis=0)[:, top]).mean(axis=1)
        wr = zscore(features["baseline"][story][:, 0])
        n = min(len(sig), len(wr))
        sig, wr = sig[:n], wr[:n]
        lags = np.arange(-max_lag, max_lag + 1)
        rs = []
        for L in lags:
            x = make_delayed(wr[:, None], [int(L)])[:, 0]
            rs.append(np.corrcoef(x, sig)[0, 1])
        peak = int(lags[int(np.nanargmax(rs))])
        rows.append({"story": story, "peak_lag_trs": peak, "peak_r": float(np.nanmax(rs)),
                     "suggested_onset_shift_s": (peak - 3) * tr})
    return pd.DataFrame(rows)
