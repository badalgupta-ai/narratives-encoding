"""Synthetic data with a known answer, used by the tests and the demo.

Ground truth built in:
- 'Default' parcels are driven by language layer 4.
- 'Language' parcels are driven by language layer 1.
- 'Auditory' parcels are driven by the audio features.
- 'Visual' parcels get no stimulus signal at all (pure noise).
Adjacent layers share variance, so the layer curves are smooth like real ones.
"""
from __future__ import annotations

import numpy as np
from scipy.ndimage import gaussian_filter1d

from .design import make_delayed, zscore

NETWORKS = {"Default": 15, "Language": 15, "Auditory": 15, "Visual": 15}
TRUE_LAYER = {"Default": 4, "Language": 1}


def _smooth(rng, n, d, sigma=2.0):
    return zscore(gaussian_filter1d(rng.standard_normal((n, d)), sigma, axis=0))


def make_dataset(n_stories=4, n_trs=320, n_subjects=8, n_layers=7, dim=24,
                 signal_sd=1.0, noise_sd=1.6, seed=0):
    rng = np.random.default_rng(seed)
    labels, networks = [], []
    for net, k in NETWORKS.items():
        for i in range(k):
            labels.append(f"Syn_{net}_{i+1}")
            networks.append(net)
    P = len(labels)
    nets = np.array(networks)
    hrf = [1, 2, 3, 4]
    hrf_w = np.array([0.3, 1.0, 0.8, 0.3])

    w_text = {net: rng.standard_normal((dim, (nets == net).sum())) / np.sqrt(dim)
              for net in TRUE_LAYER}
    w_audio = rng.standard_normal((16, (nets == "Auditory").sum())) / 4.0

    features: dict = {f"text_L{k}": {} for k in range(n_layers)}
    features["audio"], features["baseline"] = {}, {}
    brain: dict = {}
    for s in range(n_stories):
        name = f"story{s+1}"
        base = [_smooth(rng, n_trs, dim) for _ in range(n_layers)]
        layers = [base[0]]
        for k in range(1, n_layers):
            layers.append(zscore(0.6 * layers[k - 1] + 0.8 * base[k]))
        audio = _smooth(rng, n_trs, 16, 1.0)
        for k in range(n_layers):
            features[f"text_L{k}"][name] = layers[k]
        features["audio"][name] = audio
        features["baseline"][name] = np.abs(rng.normal(2.5, 1.0, (n_trs, 1)))

        signal = np.zeros((n_trs, P))
        for net, k in TRUE_LAYER.items():
            d = make_delayed(layers[k], hrf)
            w = np.vstack([hw * w_text[net] for hw in hrf_w])
            signal[:, nets == net] = d @ w
        d = make_delayed(audio, hrf)
        w = np.vstack([hw * w_audio for hw in hrf_w])
        signal[:, nets == "Auditory"] = d @ w
        signal = zscore(signal) * signal_sd
        signal[:, nets == "Visual"] = 0.0

        brain[name] = {
            f"{j+1:03d}": signal + noise_sd * _smooth(rng, n_trs, P, 1.0)
            for j in range(n_subjects)
        }
    truth = {"true_layer": TRUE_LAYER, "null_network": "Visual"}
    return brain, features, labels, networks, truth
