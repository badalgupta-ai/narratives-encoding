import json

import numpy as np
import pytest

from narrenc.alignment import bin_mean, lanczos_resample, load_gentle, tr_times
from narrenc.analysis import run_all
from narrenc.ceiling import loo_isc, noise_ceiling
from narrenc.data import alpha_grid, load_config, network_of
from narrenc.design import make_delayed
from narrenc.encoding import RidgeSVD, fdr_bh
from narrenc.synthetic import make_dataset


def test_make_delayed_shifts_without_wrap():
    x = np.arange(5, dtype=float)[:, None]
    d = make_delayed(x, [0, 2])
    assert d[:, 0].tolist() == [0, 1, 2, 3, 4]
    assert d[:, 1].tolist() == [0, 0, 0, 1, 2]


def test_ridge_matches_closed_form():
    rng = np.random.default_rng(0)
    x, y = rng.standard_normal((80, 10)), rng.standard_normal((80, 3))
    a = 5.0
    w = np.linalg.solve(x.T @ x + a * np.eye(10), x.T @ y)
    assert np.allclose(RidgeSVD(x, y).predict(x, a), x @ w)


def test_lanczos_preserves_slow_signal():
    t_old = np.sort(np.random.default_rng(1).uniform(0, 300, 3000))
    slow = np.sin(2 * np.pi * t_old / 60)
    new_t = tr_times(200, 1.5)
    out = lanczos_resample(slow, t_old, new_t)[:, 0]
    target = np.sin(2 * np.pi * new_t / 60)
    assert np.corrcoef(out[5:-5], target[5:-5])[0, 1] > 0.95


def test_bin_mean():
    out = bin_mean(np.array([1.0, 3.0, 10.0]), np.array([0.1, 0.2, 2.0]), 3, 1.5)
    assert out[:, 0].tolist() == [2.0, 10.0, 0.0]


def test_gentle_interpolates_missing(tmp_path):
    words = [
        {"word": "the", "case": "success", "start": 0.0, "end": 0.2},
        {"word": "um", "case": "not-found-in-audio"},
        {"word": "pie", "case": "success", "start": 1.0, "end": 1.2},
    ]
    p = tmp_path / "align.json"
    p.write_text(json.dumps({"words": words}))
    df = load_gentle(p)
    assert len(df) == 3 and 0.2 < df.loc[1, "mid"] < 1.0


def test_fdr():
    p = np.array([0.001, 0.01, 0.04, 0.5, 0.9])
    assert fdr_bh(p, 0.05).tolist() == [True, True, False, False, False]


def test_isc_higher_with_shared_signal():
    rng = np.random.default_rng(0)
    shared = rng.standard_normal((200, 2))
    shared[:, 1] = 0
    subs = [shared + rng.standard_normal((200, 2)) for _ in range(6)]
    isc = loo_isc(subs)
    assert isc[0] > 0.4 and abs(isc[1]) < 0.15


def test_network_parsing():
    assert network_of("7Networks_LH_Default_Temp_1") == "Default"


@pytest.fixture(scope="module")
def demo_results(tmp_path_factory):
    cfg = load_config(None)
    cfg.update({"trim_trs": {"start": 5, "end": 2}, "n_permutations": 200,
                "max_crosssubject_per_story": 3})
    brain, feats, labels, nets, truth = make_dataset(seed=0)
    res = run_all(brain, feats, labels, nets, cfg, alpha_grid(cfg),
                  tmp_path_factory.mktemp("res"))
    return res, np.array(nets), truth


def test_recovers_true_layers(demo_results):
    res, nets, truth = demo_results
    for net, layer in truth["true_layer"].items():
        curve = res["r_layers"][:, nets == net].mean(axis=1)
        assert int(np.argmax(curve)) == layer, (net, curve.round(3))


def test_null_network_not_significant(demo_results):
    res, nets, _ = demo_results
    false_pos = res["sig_best"][nets == "Visual"].mean()
    assert false_pos <= 0.1


def test_best_layer_network_significant(demo_results):
    res, nets, truth = demo_results
    layer = int(res["best_layer"].split("L")[-1])
    net = [n for n, k in truth["true_layer"].items() if k == layer][0]
    assert res["sig_best"][nets == net].mean() > 0.8


def test_audio_wins_in_auditory(demo_results):
    res, nets, _ = demo_results
    m = res["modality_r"]
    aud = nets == "Auditory"
    assert m["audio"][aud].mean() > m["semantic"][aud].mean() + 0.1
    part = res["partition"]
    assert part["unique_b"][aud].mean() > part["unique_a"][aud].mean()


def test_noise_ceiling_matches_true_signal_corr():
    rng = np.random.default_rng(3)
    s = rng.standard_normal((2000, 1))
    subs = [s + 1.5 * rng.standard_normal((2000, 1)) for _ in range(10)]
    true_r = np.mean([np.corrcoef(x[:, 0], s[:, 0])[0, 1] for x in subs])
    assert abs(noise_ceiling(subs)[0] - true_r) < 0.03
    assert loo_isc(subs)[0] < true_r


def test_model_does_not_beat_ceiling(demo_results):
    res, nets, _ = demo_results
    sig = res["sig_best"]
    assert np.all(res["r_individual"][sig] <= res["ceiling"][sig] + 0.05)
