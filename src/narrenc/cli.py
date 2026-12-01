"""Command line entry point.

    narrenc demo                       # synthetic end-to-end run, no downloads
    narrenc features -c configs/default.yaml
    narrenc check-alignment -c configs/default.yaml
    narrenc fit -c configs/default.yaml
    narrenc figures -c configs/default.yaml
    narrenc all -c configs/default.yaml
"""
from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path

import numpy as np

log = logging.getLogger("narrenc")


# ------------------------------------------------------------------ helpers
def _feature_dir(cfg) -> Path:
    return Path(cfg["cache_dir"]) / "features"


def compute_features(cfg: dict) -> None:
    from . import data, features as F

    out = _feature_dir(cfg)
    out.mkdir(parents=True, exist_ok=True)
    tr = cfg["tr"]
    text_model = tok = audio_model = None
    for story in cfg["stories"]:
        meta = data.story_meta(cfg, story)
        n = meta["n_trs"]
        words = meta["words"]
        audio = F.load_audio(meta["audio"]) if meta["audio"] else None

        np.save(out / f"{story}__baseline.npy", F.baseline_features(words, audio, n, tr))

        if not (out / f"{story}__text_L0.npy").exists():
            if text_model is None:
                from transformers import AutoModel, AutoTokenizer
                tok = AutoTokenizer.from_pretrained(cfg["text_model"], add_prefix_space=True)
                text_model = AutoModel.from_pretrained(cfg["text_model"])
            emb = F.text_layer_embeddings(words["word"].tolist(), cfg["text_model"],
                                          cfg["context_tokens"], cfg["keep_context"],
                                          model=text_model, tokenizer=tok)
            per_tr = F.layers_to_trs(emb, words["mid"].to_numpy(), n, tr, cfg["resample"])
            for k, layer in enumerate(per_tr):
                np.save(out / f"{story}__text_L{k}.npy", layer.astype(np.float32))

        if audio is not None and not (out / f"{story}__audio.npy").exists():
            if audio_model is None:
                from transformers import AutoModel
                audio_model = AutoModel.from_pretrained(cfg["audio_model"])
            a = F.audio_layer_features(audio, n, tr, cfg["audio_model"], cfg["audio_layer"],
                                       model=audio_model)
            np.save(out / f"{story}__audio.npy", a.astype(np.float32))
        log.info("features done: %s (%d TRs, %d words)", story, n, len(words))


def load_features(cfg: dict) -> dict:
    feats: dict = {}
    for f in sorted(_feature_dir(cfg).glob("*.npy")):
        story, name = f.stem.split("__")
        if story in cfg["stories"]:
            feats.setdefault(name, {})[story] = np.load(f)
    return feats


def load_real_brain(cfg: dict):
    from . import data

    atlas_img, labels, networks = data.get_atlas(cfg)
    brain = {}
    for story in cfg["stories"]:
        meta = data.story_meta(cfg, story)
        subs = data.load_brain(cfg, story, meta["n_trs"], atlas_img)
        log.info("%s: %d subjects", story, len(subs))
        if subs:
            brain[story] = subs
    return brain, labels, networks, atlas_img


def load_results(out_dir: Path, cfg: dict, labels, networks) -> dict:
    z = np.load(out_dir / "results.npz")
    summ = json.loads((out_dir / "summary.json").read_text())
    res = {"labels": labels, "networks": networks, "best_layer": summ["best_layer"]}
    for k in z.files:
        if "__" in k:
            group, sub = k.split("__")
            res.setdefault(group, {})[sub] = z[k]
        else:
            res[k] = z[k]
    res["layer_names"] = [f"text_L{i}" for i in range(len(res["r_layers"]))]
    return res


# ----------------------------------------------------------------- commands
def cmd_demo(args) -> None:
    from .analysis import run_all
    from .data import load_config, alpha_grid
    from .plotting import all_figures
    from .synthetic import make_dataset

    cfg = load_config(None)
    cfg.update({"trim_trs": {"start": 5, "end": 2}, "n_permutations": 500,
                "max_crosssubject_per_story": 4})
    brain, feats, labels, nets, _ = make_dataset(seed=args.seed)
    out = Path(args.out)
    res = run_all(brain, feats, labels, nets, cfg, alpha_grid(cfg), out)
    all_figures(res, out, title_suffix=" (synthetic demo)")
    print((out / "summary.json").read_text())


def cmd_features(args) -> None:
    from .data import load_config
    compute_features(load_config(args.config))


def cmd_check(args) -> None:
    from .analysis import check_alignment
    from .data import load_config

    cfg = load_config(args.config)
    brain, *_ = load_real_brain(cfg)
    print(check_alignment(brain, load_features(cfg), cfg["tr"]).to_string(index=False))


def cmd_fit(args) -> None:
    from .analysis import run_all
    from .data import alpha_grid, load_config
    from .plotting import all_figures

    cfg = load_config(args.config)
    brain, labels, networks, atlas_img = load_real_brain(cfg)
    res = run_all(brain, load_features(cfg), labels, networks, cfg, alpha_grid(cfg),
                  cfg["results_dir"])
    all_figures(res, Path(cfg["results_dir"]) / "figures", atlas_img)
    print((Path(cfg["results_dir"]) / "summary.json").read_text())


def cmd_figures(args) -> None:
    from .data import get_atlas, load_config
    from .plotting import all_figures

    cfg = load_config(args.config)
    atlas_img, labels, networks = get_atlas(cfg)
    out = Path(cfg["results_dir"])
    all_figures(load_results(out, cfg, labels, networks), out / "figures", atlas_img)


def cmd_all(args) -> None:
    cmd_features(args)
    cmd_fit(args)


def main(argv=None) -> None:
    p = argparse.ArgumentParser(prog="narrenc", description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("-v", "--verbose", action="store_true")
    sub = p.add_subparsers(dest="cmd", required=True)

    d = sub.add_parser("demo", help="run everything on synthetic data")
    d.add_argument("--out", default="results/demo")
    d.add_argument("--seed", type=int, default=0)
    d.set_defaults(func=cmd_demo)

    for name, fn in [("features", cmd_features), ("check-alignment", cmd_check),
                     ("fit", cmd_fit), ("figures", cmd_figures), ("all", cmd_all)]:
        s = sub.add_parser(name)
        s.add_argument("-c", "--config", default="configs/default.yaml")
        s.set_defaults(func=fn)

    args = p.parse_args(argv)
    logging.basicConfig(level=logging.INFO if args.verbose else logging.WARNING,
                        format="%(levelname)s %(name)s: %(message)s")
    args.func(args)


if __name__ == "__main__":
    main()
