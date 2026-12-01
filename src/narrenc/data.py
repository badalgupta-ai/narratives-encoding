"""Config, file discovery and parcellation for the Narratives dataset (OpenNeuro ds002345)."""
from __future__ import annotations

import glob
import json
import logging
import re
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from .alignment import load_gentle

log = logging.getLogger(__name__)

DEFAULTS = {
    "data_root": "data/narratives",
    "cache_dir": "cache",
    "results_dir": "results",
    "tr": 1.5,
    "stories": ["pieman", "tunnel", "lucy", "prettymouth"],
    "max_subjects_per_story": 15,
    "bold_pattern": "derivatives/afni-nosmooth/sub-*/func/"
    "sub-*_task-{story}_*space-MNI152NLin2009cAsym*desc-clean_bold.nii.gz",
    "transcript_pattern": "stimuli/gentle/{story}/align.json",
    "audio_pattern": "stimuli/{story}_audio.wav",
    "exclude_file": "code/scan_exclude.json",
    "stimulus_onset_s": {},
    "atlas": {"n_rois": 400, "yeo_networks": 7, "resolution_mm": 2},
    "trim_trs": {"start": 10, "end": 5},
    "delays": [1, 2, 3, 4, 5],
    "text_model": "gpt2",
    "context_tokens": 512,
    "keep_context": 256,
    "audio_model": "facebook/wav2vec2-base",
    "audio_layer": 6,
    "resample": "lanczos",
    "alphas": {"log10_min": 0, "log10_max": 6, "n": 13},
    "semantic_layer": "auto",
    "max_crosssubject_per_story": 10,
    "n_permutations": 1000,
    "fdr_q": 0.05,
    "seed": 0,
}


def load_config(path: str | Path | None = None) -> dict:
    cfg = json.loads(json.dumps(DEFAULTS))
    if path:
        with open(path) as f:
            user = yaml.safe_load(f) or {}
        for k, v in user.items():
            if isinstance(v, dict) and isinstance(cfg.get(k), dict):
                cfg[k].update(v)
            else:
                cfg[k] = v
    return cfg


def alpha_grid(cfg: dict) -> np.ndarray:
    a = cfg["alphas"]
    return np.logspace(a["log10_min"], a["log10_max"], a["n"])


def subject_id(path: str) -> str:
    m = re.search(r"sub-([A-Za-z0-9]+)", Path(path).name)
    return m.group(1) if m else Path(path).name


def load_exclusions(root: Path, rel: str) -> list[str]:
    """Flatten every string in the exclusion JSON; any BOLD file whose name
    contains one of them is skipped."""
    p = root / rel
    if not p.exists():
        return []
    out: list[str] = []

    def walk(x):
        if isinstance(x, str):
            out.append(x)
        elif isinstance(x, dict):
            for v in x.values():
                walk(v)
        elif isinstance(x, list):
            for v in x:
                walk(v)

    walk(json.loads(p.read_text()))
    return [s for s in out if len(s) > 6]


def find_bold(cfg: dict, story: str) -> dict[str, str]:
    """One BOLD file per subject for a story (first run if there are several)."""
    root = Path(cfg["data_root"])
    files = sorted(glob.glob(str(root / cfg["bold_pattern"].format(story=story))))
    excl = load_exclusions(root, cfg["exclude_file"])
    picked: dict[str, str] = {}
    for f in files:
        if any(e in Path(f).name for e in excl):
            continue
        picked.setdefault(subject_id(f), f)
    subs = sorted(picked)[: cfg["max_subjects_per_story"]]
    return {s: picked[s] for s in subs}


def stimulus_onset(cfg: dict, story: str, sub: str) -> float:
    """Seconds from scan start to story start.

    Order: config override, then a BIDS events.tsv, then 0 with a warning.
    Always confirm with `narrenc check-alignment`.
    """
    if story in cfg["stimulus_onset_s"]:
        return float(cfg["stimulus_onset_s"][story])
    root = Path(cfg["data_root"])
    cands = sorted(glob.glob(str(root / f"sub-{sub}/func/sub-{sub}_task-{story}*_events.tsv")))
    cands += sorted(glob.glob(str(root / f"task-{story}_events.tsv")))
    for c in cands:
        ev = pd.read_csv(c, sep="\t")
        if len(ev) and "onset" in ev:
            return float(ev["onset"].iloc[0])
    log.warning("No onset found for %s sub-%s; using 0 s. Run check-alignment.", story, sub)
    return 0.0


def get_atlas(cfg: dict):
    from nilearn import datasets

    a = cfg["atlas"]
    atlas = datasets.fetch_atlas_schaefer_2018(
        n_rois=a["n_rois"], yeo_networks=a["yeo_networks"], resolution_mm=a["resolution_mm"]
    )
    labels = [l.decode() if isinstance(l, bytes) else str(l) for l in atlas["labels"]]
    labels = [l for l in labels if l.lower() != "background"]
    return atlas["maps"], labels, [network_of(l) for l in labels]


def network_of(label: str) -> str:
    """'7Networks_LH_Default_Temp_1' -> 'Default'."""
    parts = label.split("_")
    return parts[2] if len(parts) > 2 else label


_ATLAS_ON_GRID: dict = {}


def _atlas_on_grid(atlas_img, ref_img):
    """Atlas resampled (nearest neighbour) onto the data grid, cached per grid."""
    import nibabel as nib
    from nilearn.image import resample_to_img

    key = (ref_img.shape[:3], ref_img.affine.round(4).tobytes())
    if key not in _ATLAS_ON_GRID:
        ref3d = nib.Nifti1Image(np.zeros(ref_img.shape[:3], np.int8), ref_img.affine)
        lab = resample_to_img(atlas_img, ref3d, interpolation="nearest",
                              force_resample=True, copy_header=True)
        _ATLAS_ON_GRID[key] = np.asarray(lab.dataobj).astype(int).ravel()
    return _ATLAS_ON_GRID[key]


def parcellate(bold_path: str, atlas_img, cache_dir: Path, n_labels: int | None = None) -> np.ndarray:
    """Mean BOLD signal in every atlas parcel -> (T, n_labels).

    The atlas is moved onto the data grid (not the other way round), and the
    4D image is read in chunks, so memory stays low even for 25-minute scans.
    Parcels with no voxels in the data come out as zeros, so every subject
    always has the same columns.
    """
    import nibabel as nib
    from scipy import sparse

    cache_dir.mkdir(parents=True, exist_ok=True)
    out = cache_dir / (Path(bold_path).name.split(".nii")[0] + ".npy")
    if out.exists():
        return np.load(out)
    if isinstance(atlas_img, (str, Path)):
        atlas_img = nib.load(atlas_img)
    img = nib.load(bold_path)
    labels = _atlas_on_grid(atlas_img, img)
    n_labels = n_labels or int(np.asarray(atlas_img.dataobj).max())
    vox = np.where(labels > 0)[0]
    counts = np.bincount(labels[vox] - 1, minlength=n_labels).astype(float)
    weights = np.zeros_like(counts)
    weights[counts > 0] = 1.0 / counts[counts > 0]
    M = sparse.csr_matrix((weights[labels[vox] - 1], (labels[vox] - 1, np.arange(len(vox)))),
                          shape=(n_labels, len(vox)))
    n_t = img.shape[3]
    ts = np.zeros((n_t, n_labels), np.float32)
    for t0 in range(0, n_t, 100):
        block = np.asarray(img.dataobj[..., t0 : t0 + 100], dtype=np.float32)
        block = block.reshape(-1, block.shape[-1])[vox]
        ts[t0 : t0 + block.shape[1]] = (M @ block).T
    np.save(out, ts)
    return ts


def story_meta(cfg: dict, story: str) -> dict:
    """Words, audio path and stimulus length in TRs for one story."""
    root = Path(cfg["data_root"])
    words = load_gentle(root / cfg["transcript_pattern"].format(story=story))
    audio = root / cfg["audio_pattern"].format(story=story)
    if audio.exists():
        from scipy.io import wavfile

        rate, x = wavfile.read(audio)
        duration = len(x) / rate
    else:
        log.warning("Audio not found for %s; audio features will be skipped.", story)
        audio, duration = None, float(words["end"].max()) + 2.0
    n_trs = int(np.ceil(duration / cfg["tr"]))
    return {"words": words, "audio": audio, "n_trs": n_trs}


def load_brain(cfg: dict, story: str, n_stim_trs: int, atlas_img) -> dict[str, np.ndarray]:
    """Parcel time series cut to the story window, per subject."""
    tr = cfg["tr"]
    out = {}
    for sub, path in find_bold(cfg, story).items():
        ts = parcellate(path, atlas_img, Path(cfg["cache_dir"]) / "parcels")
        start = int(round(stimulus_onset(cfg, story, sub) / tr))
        seg = ts[start : start + n_stim_trs]
        if len(seg) < 0.9 * n_stim_trs:
            log.warning("sub-%s %s too short (%d/%d TRs); skipped", sub, story, len(seg), n_stim_trs)
            continue
        out[sub] = seg
    if out:
        n = min(len(v) for v in out.values())
        out = {k: v[:n] for k, v in out.items()}
    return out
