"""Figures. Brain maps need the atlas; the rest work on any results dict."""
from __future__ import annotations

import logging
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

log = logging.getLogger(__name__)


def _networks(res):
    nets = np.array(res["networks"])
    return nets, list(dict.fromkeys(nets))


def layer_curves(res: dict, out: Path, title_suffix: str = "") -> None:
    nets, order = _networks(res)
    r = res["r_layers"]
    x = [int(n.split("L")[-1]) for n in res["layer_names"]]
    fig, ax = plt.subplots(figsize=(7, 4.2))
    for net in order:
        ax.plot(x, r[:, nets == net].mean(axis=1), marker="o", label=net)
    ax.set_xlabel("Language model layer (0 = embeddings)")
    ax.set_ylabel("Mean held-out r")
    ax.set_title("Which layer predicts which network" + title_suffix)
    ax.legend(fontsize=8, ncol=2, frameon=False)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(out / "layer_curves.png", dpi=200)
    plt.close(fig)


def modality_bars(res: dict, out: Path, title_suffix: str = "") -> None:
    nets, order = _networks(res)
    sets = list(res["modality_r"])
    w = 0.8 / len(sets)
    fig, ax = plt.subplots(figsize=(8, 4.2))
    for i, s in enumerate(sets):
        vals = [res["modality_r"][s][nets == n].mean() for n in order]
        ax.bar(np.arange(len(order)) + i * w, vals, w, label=s)
    ax.set_xticks(np.arange(len(order)) + w * (len(sets) - 1) / 2)
    ax.set_xticklabels(order, rotation=30, ha="right")
    ax.set_ylabel("Mean held-out r")
    ax.set_title("Feature sets by network" + title_suffix)
    ax.legend(fontsize=8, frameon=False)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(out / "modality_bars.png", dpi=200)
    plt.close(fig)


def ceiling_scatter(res: dict, out: Path, title_suffix: str = "") -> None:
    c, r = res["ceiling"], res["r_individual"]
    fig, ax = plt.subplots(figsize=(4.6, 4.4))
    sig = np.asarray(res["sig_best"], bool)
    ax.scatter(c[~sig], r[~sig], s=10, alpha=0.5, color="0.6", label="not significant")
    ax.scatter(c[sig], r[sig], s=12, alpha=0.8, color="C3", label="significant (FDR)")
    ax.legend(fontsize=8, frameon=False)
    lim = [min(c.min(), r.min(), 0), max(c.max(), r.max()) * 1.05]
    ax.plot(lim, lim, "k--", lw=1)
    ax.set_xlabel("Noise ceiling (sqrt of pairwise ISC)")
    ax.set_ylabel("Model r (held-out subject + story)")
    ax.set_title("Model vs ceiling" + title_suffix)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(out / "ceiling_scatter.png", dpi=200)
    plt.close(fig)


def brain_maps(res: dict, atlas_img, out: Path) -> None:
    """Parcel values painted back onto the brain (requires nilearn + atlas)."""
    from nilearn import plotting
    from nilearn.maskers import NiftiLabelsMasker

    masker = NiftiLabelsMasker(labels_img=atlas_img).fit()
    r = np.where(res["sig_best"], res["r_best"], 0.0)
    img = masker.inverse_transform(r[None, :])
    vmax = float(np.ceil(r.max() * 10) / 10)
    layer_no = res["best_layer"].split("L")[-1]
    fig = plotting.plot_img_on_surf(img, views=["lateral", "medial"], hemispheres=["left", "right"],
                                    colorbar=True, cmap="inferno", threshold=1e-6,
                                    vmin=0, vmax=vmax, symmetric_cbar=False, cbar_tick_format="%.1f",
                                    title=f"Held-out r, GPT-2 layer {layer_no} (FDR q<.05)")
    fig[0].savefig(out / "brain_r.png", dpi=200)
    plt.close("all")

    layer = res["best_layer_per_parcel"].astype(float) + 1  # +1 so layer 0 isn't blank
    layer[~res["sig_best"]] = 0
    img = masker.inverse_transform(layer[None, :])
    fig = plotting.plot_img_on_surf(img, views=["lateral", "medial"], hemispheres=["left", "right"],
                                    colorbar=True, cmap="viridis", threshold=0.5,
                                    vmin=1, vmax=float(len(res["layer_names"])), cbar_tick_format="%i",
                                    symmetric_cbar=False,
                                    title="Best GPT-2 layer per parcel (value = layer + 1)")
    fig[0].savefig(out / "brain_preferred_layer.png", dpi=200)
    plt.close("all")


def all_figures(res: dict, out: str | Path, atlas_img=None, title_suffix: str = "") -> None:
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    layer_curves(res, out, title_suffix)
    modality_bars(res, out, title_suffix)
    ceiling_scatter(res, out, title_suffix)
    if atlas_img is not None:
        try:
            brain_maps(res, atlas_img, out)
        except Exception as e:  # plotting backends vary a lot across machines
            log.warning("Brain maps failed: %s", e)
