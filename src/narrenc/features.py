"""Stimulus features: low-level baselines, language model layers, speech model layers.

torch and transformers are imported lazily so the rest of the package
(and the synthetic demo) runs without them.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
from scipy import signal
from scipy.io import wavfile

from .alignment import bin_mean, words_to_trs

TARGET_SR = 16000


# ---------------------------------------------------------------- baselines
def word_rate(word_mid_times: np.ndarray, n_trs: int, tr: float) -> np.ndarray:
    bins = np.floor(word_mid_times / tr).astype(int)
    bins = bins[(bins >= 0) & (bins < n_trs)]
    return np.bincount(bins, minlength=n_trs).astype(float)[:, None]


def load_audio(path: str | Path, sr: int = TARGET_SR) -> np.ndarray:
    """Read a wav file as mono float32 at the target sample rate."""
    rate, x = wavfile.read(path)
    x = x.astype(np.float32)
    if x.ndim > 1:
        x = x.mean(axis=1)
    peak = np.abs(x).max()
    if peak > 0:
        x /= peak
    if rate != sr:
        g = np.gcd(int(rate), sr)
        x = signal.resample_poly(x, sr // g, int(rate) // g).astype(np.float32)
    return x


def audio_envelope(audio: np.ndarray, n_trs: int, tr: float, sr: int = TARGET_SR) -> np.ndarray:
    """Broadband amplitude envelope (Hilbert), averaged within each TR."""
    env = np.abs(signal.hilbert(audio))
    b, a = signal.butter(4, 10 / (sr / 2))
    env = signal.filtfilt(b, a, env)
    step = sr // 100  # 100 Hz is plenty before averaging into 1.5 s bins
    env = env[::step]
    t = np.arange(len(env)) / 100.0
    return bin_mean(env, t, n_trs, tr)


def baseline_features(words, audio: np.ndarray | None, n_trs: int, tr: float) -> np.ndarray:
    cols = [word_rate(words["mid"].to_numpy(), n_trs, tr)]
    if audio is not None:
        cols.append(audio_envelope(audio, n_trs, tr))
    return np.hstack(cols)


# ---------------------------------------------------------- language model
def text_layer_embeddings(
    words: list[str],
    model_name: str = "gpt2",
    context_tokens: int = 512,
    keep_context: int = 256,
    device: str | None = None,
    model=None,
    tokenizer=None,
) -> np.ndarray:
    """Hidden states of every layer for every word, with a sliding context window.

    Each word is represented by the hidden state of its last sub-word token,
    so the vector only depends on the word and what came before it (causal).
    Windows overlap so that every kept token has at least `keep_context`
    tokens of preceding context (except at the start of the story).

    Returns an array of shape (n_layers + 1, n_words, hidden_size).
    """
    import torch
    from transformers import AutoModel, AutoTokenizer

    if tokenizer is None:
        tokenizer = AutoTokenizer.from_pretrained(model_name, add_prefix_space=True)
    if model is None:
        model = AutoModel.from_pretrained(model_name)
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    model = model.to(device).eval()

    enc = tokenizer(words, is_split_into_words=True, add_special_tokens=False)
    ids = np.array(enc["input_ids"])
    word_ids = np.array([-1 if w is None else w for w in enc.word_ids()])
    n_tok = len(ids)
    if keep_context >= context_tokens:
        raise ValueError("keep_context must be smaller than context_tokens")

    states = None
    start = 0
    first = True
    while True:
        stop = min(start + context_tokens, n_tok)
        with torch.no_grad():
            out = model(
                torch.tensor(ids[start:stop])[None].to(device), output_hidden_states=True
            )
        h = torch.stack(out.hidden_states)[:, 0].float().cpu().numpy()  # (L+1, T, D)
        if states is None:
            states = np.zeros((h.shape[0], n_tok, h.shape[2]), dtype=np.float32)
        keep_from = 0 if first else keep_context
        states[:, start + keep_from : stop] = h[:, keep_from:]
        if stop == n_tok:
            break
        start = stop - keep_context
        first = False

    n_words = len(words)
    last_tok = np.full(n_words, -1)
    for t, w in enumerate(word_ids):
        if w >= 0:
            last_tok[w] = t
    missing = last_tok < 0
    if missing.any():  # empty strings etc.: reuse previous word's token
        for i in np.where(missing)[0]:
            last_tok[i] = last_tok[i - 1] if i > 0 else 0
    return states[:, last_tok]


# ------------------------------------------------------------- speech model
def audio_layer_features(
    audio: np.ndarray,
    n_trs: int,
    tr: float,
    model_name: str = "facebook/wav2vec2-base",
    layer: int = 6,
    chunk_s: float = 20.0,
    device: str | None = None,
    model=None,
) -> np.ndarray:
    """Mean hidden state of one speech-model layer within each TR."""
    import torch
    from transformers import AutoModel

    if model is None:
        model = AutoModel.from_pretrained(model_name)
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    model = model.to(device).eval()

    frames, times = [], []
    step = int(chunk_s * TARGET_SR)
    for s in range(0, len(audio), step):
        chunk = audio[s : s + step]
        if len(chunk) < TARGET_SR // 10:
            break
        chunk = (chunk - chunk.mean()) / (chunk.std() + 1e-7)
        with torch.no_grad():
            out = model(torch.tensor(chunk)[None].to(device), output_hidden_states=True)
        h = out.hidden_states[layer][0].float().cpu().numpy()
        frame_dt = len(chunk) / TARGET_SR / h.shape[0]
        frames.append(h)
        times.append(s / TARGET_SR + (np.arange(h.shape[0]) + 0.5) * frame_dt)
    return bin_mean(np.vstack(frames), np.concatenate(times), n_trs, tr)


def layers_to_trs(layer_emb: np.ndarray, word_times: np.ndarray, n_trs: int, tr: float,
                  method: str = "lanczos") -> np.ndarray:
    """(L, n_words, D) -> (L, n_trs, D)."""
    return np.stack([words_to_trs(e, word_times, n_trs, tr, method) for e in layer_emb])
