"""Windows, labels, normalisation and epoch sampling (pure numpy, framework-agnostic).

Design (see ADR 0005):
  * Recordings stay CONTINUOUS in memory; windows are just (recording, start) pairs.
  * Labels follow the overlap rule: a window is ictal if >= `overlap` of it lies
    inside an annotated seizure.
  * Normalisation is per recording and robust: (x - median) / (IQR / 1.349), so a
    child with 5x larger EEG amplitude does not look "more epileptic" (EDA fig 02).
  * Training epochs are RE-SAMPLED every epoch:
        - positives: any start whose window is ictal (continuous time jitter),
          subject-balanced so chb12 (40 seizures) does not dominate;
        - negatives: random starts over all inter-ictal time, so across epochs
          the model sees the full diversity of background EEG instead of a fixed
          small subset.
  * Validation / test use plain sliding windows over complete recordings
    (natural prevalence, clinically meaningful).
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from .processed import ProcessedDataset

IQR_TO_STD = 1.349  # IQR of a standard normal distribution


# ----------------------------------------------------------------------------- labels
def overlap_fraction(starts_s: np.ndarray, win_s: float, seizures: list[tuple[float, float]]) -> np.ndarray:
    """Fraction of each window [t, t+win) covered by seizures (max over seizures)."""
    starts_s = np.asarray(starts_s, dtype=float)
    frac = np.zeros_like(starts_s)
    for s, e in seizures:
        inter = np.clip(np.minimum(starts_s + win_s, e) - np.maximum(starts_s, s), 0, None)
        frac = np.maximum(frac, inter / win_s)
    return frac


def window_labels(starts_s, win_s, seizures, overlap=0.5) -> np.ndarray:
    return (overlap_fraction(starts_s, win_s, seizures) >= overlap).astype(np.int8)


# ----------------------------------------------------------------------------- store
@dataclass
class Recording:
    subject: str
    file: str
    sfreq: float
    x: np.ndarray                         # [channels, samples], normalised float32
    seizures: list[tuple[float, float]] = field(default_factory=list)

    @property
    def duration_s(self) -> float:
        return self.x.shape[1] / self.sfreq


def robust_normalise(x: np.ndarray, median: np.ndarray, iqr: np.ndarray, clip: float | None) -> np.ndarray:
    scale = np.asarray(iqr, dtype=np.float32) / IQR_TO_STD
    scale[scale < 1e-6] = 1.0                       # flat channel guard
    y = (x - np.asarray(median, dtype=np.float32)[:, None]) / scale[:, None]
    if clip:
        np.clip(y, -clip, clip, out=y)
    return y.astype(np.float32, copy=False)


class RecordingStore:
    """All recordings of the requested subjects, normalised and held in RAM."""

    def __init__(self, ds: ProcessedDataset, subjects: list[str], clip: float | None = 20.0):
        self.recordings: list[Recording] = []
        rec = ds.recordings[ds.recordings["subject"].isin(subjects)].sort_values(["subject", "file"])
        for _, r in rec.iterrows():
            stats = json.loads(Path(r.npy_path).with_suffix(".json").read_text())["stats"]
            x = np.load(r.npy_path)
            x = robust_normalise(x, stats["median"], stats["iqr"], clip)
            self.recordings.append(Recording(r.subject, r.file, float(r.sfreq), x, ds.seizures_of(r.file)))

    def by_subject(self, subjects: list[str]) -> list[int]:
        s = set(subjects)
        return [i for i, r in enumerate(self.recordings) if r.subject in s]

    def window(self, idx: int, start: int, n: int, ctx: int | None = None) -> np.ndarray:
        """Samples [start, start+n). With `ctx` > n, return `ctx` samples centred on that target
        (context before and after), zero-padded (= channel median) beyond the recording edges."""
        x = self.recordings[idx].x
        if not ctx or ctx <= n:
            return x[:, start:start + n]
        return context_window(x, start, n, ctx)


# ----------------------------------------------------------------------------- long-context input
def input_samples(data_cfg: dict, sfreq: float) -> int:
    """Model input length in samples: `context_s` if configured (models that look before and after
    the labelled window), else `window_s`. The context is symmetric, so ctx - win is made even."""
    n_win = int(round(data_cfg["window_s"] * sfreq))
    ctx_s = data_cfg.get("context_s")
    if not ctx_s or ctx_s <= data_cfg["window_s"]:
        return n_win
    n_ctx = int(round(ctx_s * sfreq))
    return n_ctx + ((n_ctx - n_win) % 2)


def context_window(x: np.ndarray, start: int, n_win: int, n_ctx: int) -> np.ndarray:
    """[C, n_ctx] centred on the target [start, start+n_win), zero-padded outside the recording."""
    pad = (n_ctx - n_win) // 2
    a, b = start - pad, start - pad + n_ctx
    if a >= 0 and b <= x.shape[1]:
        return x[:, a:b]
    out = np.zeros((x.shape[0], n_ctx), dtype=x.dtype)
    sa, sb = max(a, 0), min(b, x.shape[1])
    if sb > sa:
        out[:, sa - a:sb - a] = x[:, sa:sb]
    return out


def pad_for_context(x: np.ndarray, n_win: int, n_ctx: int) -> np.ndarray:
    """Zero-pad a recording so that sliding n_ctx windows line up with sliding n_win targets."""
    if n_ctx <= n_win:
        return x
    pad = (n_ctx - n_win) // 2
    return np.pad(x, ((0, 0), (pad, n_ctx - n_win - pad)))


# ----------------------------------------------------------------------------- sampling
@dataclass
class EpochIndex:
    rec: np.ndarray      # recording index in the store
    start: np.ndarray    # start sample
    label: np.ndarray    # 0 / 1


def _positive_candidates(store: RecordingStore, rec_ids: list[int], win_s: float, overlap: float,
                         grid_s: float = 0.125):
    """All (recording, start_sample) pairs on a fine grid whose window is ictal."""
    recs, starts, subj = [], [], []
    for i in rec_ids:
        r = store.recordings[i]
        for s, e in r.seizures:
            grid = np.arange(max(0.0, s - win_s), min(e, r.duration_s - win_s) + 1e-9, grid_s)
            ok = grid[overlap_fraction(grid, win_s, [(s, e)]) >= overlap]
            recs.append(np.full(len(ok), i))
            starts.append(np.round(ok * r.sfreq).astype(np.int64))
            subj += [r.subject] * len(ok)
    if not recs:
        return np.array([], int), np.array([], np.int64), np.array([], object)
    return np.concatenate(recs), np.concatenate(starts), np.array(subj, dtype=object)


def sample_epoch(store: RecordingStore, subjects: list[str], win_s: float, overlap: float,
                 n_pos: int, neg_ratio: float, subject_balanced: bool, rng: np.random.Generator
                 ) -> EpochIndex:
    rec_ids = store.by_subject(subjects)
    sf = store.recordings[rec_ids[0]].sfreq
    n_win = int(round(win_s * sf))

    # ---- positives (with replacement: short-seizure subjects are re-used with jitter)
    p_rec, p_start, p_subj = _positive_candidates(store, rec_ids, win_s, overlap)
    if len(p_rec) == 0:
        raise ValueError("no ictal windows for the requested subjects")
    if subject_balanced:                       # every subject gets the same total weight
        uniq, counts = np.unique(p_subj, return_counts=True)
        per_subject = dict(zip(uniq, counts, strict=True))
        weights = np.array([1.0 / per_subject[s] for s in p_subj])
    else:
        weights = np.ones(len(p_rec))
    pick = rng.choice(len(p_rec), size=n_pos, replace=True, p=weights / weights.sum())
    pos = (p_rec[pick], p_start[pick])

    # ---- negatives: subject chosen uniformly (if balanced), then recording by duration
    n_neg = int(round(n_pos * neg_ratio))
    by_subj: dict[str, list[int]] = {}
    for i in rec_ids:
        by_subj.setdefault(store.recordings[i].subject, []).append(i)
    names = sorted(by_subj)
    neg_rec, neg_start = [], []
    while sum(len(a) for a in neg_rec) < n_neg:
        m = 2 * (n_neg - sum(len(a) for a in neg_rec)) + 16
        if subject_balanced:
            subj_pick = rng.integers(len(names), size=m)
            cand = np.empty(m, dtype=int)
            for k, s_idx in enumerate(subj_pick):
                ids = by_subj[names[s_idx]]
                dur = np.array([store.recordings[i].duration_s for i in ids])
                cand[k] = ids[rng.choice(len(ids), p=dur / dur.sum())]
        else:
            dur = np.array([store.recordings[i].duration_s for i in rec_ids])
            cand = np.array(rec_ids)[rng.choice(len(rec_ids), size=m, p=dur / dur.sum())]
        n_samp = np.array([store.recordings[i].x.shape[1] for i in cand])
        starts = (rng.random(m) * (n_samp - n_win)).astype(np.int64)
        keep = np.array([
            overlap_fraction([st / sf], win_s, store.recordings[i].seizures)[0] < overlap
            for i, st in zip(cand, starts, strict=True)])
        neg_rec.append(cand[keep])
        neg_start.append(starts[keep])
    neg = (np.concatenate(neg_rec)[:n_neg], np.concatenate(neg_start)[:n_neg])

    rec = np.concatenate([pos[0], neg[0]])
    start = np.concatenate([pos[1], neg[1]])
    label = np.concatenate([np.ones(n_pos, np.int8), np.zeros(n_neg, np.int8)])
    order = rng.permutation(len(rec))
    return EpochIndex(rec[order], start[order], label[order])


# ----------------------------------------------------------------------------- sliding windows
def sliding_starts(n_samples: int, n_win: int, n_step: int) -> np.ndarray:
    """Start samples of all complete windows."""
    if n_samples < n_win:
        return np.array([], dtype=np.int64)
    return np.arange(0, n_samples - n_win + 1, n_step, dtype=np.int64)


def sliding_view(x: np.ndarray, n_win: int, n_step: int) -> np.ndarray:
    """[windows, channels, n_win] VIEW (no copy) of a [channels, samples] array."""
    v = np.lib.stride_tricks.sliding_window_view(x, n_win, axis=1)[:, ::n_step]   # [C, W, n_win]
    return v.transpose(1, 0, 2)
