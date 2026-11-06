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


# ----------------------------------------------------------------------------- causal normalisation
CAUSAL_DIR = "causal_norm"          # sub-folder of a processed dataset holding the cached arrays


def causal_normalise(x: np.ndarray, sfreq: float, clip: float | None = 20.0, window_s: float = 1800.0,
                     update_s: float = 60.0, min_history_s: float = 300.0, subsample: int = 4) -> np.ndarray:
    """Past-only running robust normalisation (prereg §4, causal variant).

    The recording is processed in blocks of `update_s`. Each block is normalised with the
    per-channel median and IQR of the PRECEDING `window_s` seconds only (every `subsample`-th
    sample, for speed). Blocks with less than `min_history_s` of history are set to 0 (no
    baseline yet; their windows are outside the evaluable time).
    """
    n = x.shape[1]
    blk, win = int(round(update_s * sfreq)), int(round(window_s * sfreq))
    hist = int(round(min_history_s * sfreq))
    y = np.zeros(x.shape, dtype=np.float32)
    for b in range(0, n, blk):
        if b < hist:
            continue
        past = x[:, max(0, b - win):b:subsample].astype(np.float64)
        q25, med, q75 = np.percentile(past, [25, 50, 75], axis=1)
        y[:, b:b + blk] = robust_normalise(x[:, b:b + blk], med, q75 - q25, clip)
    return y


def causal_cache_path(npy_path: str | Path) -> Path:
    p = Path(npy_path)
    return p.parent.parent.parent / CAUSAL_DIR / p.parent.name / p.name


def build_causal_cache(ds: ProcessedDataset, clip: float | None = 20.0, n_jobs: int = 8,
                       overwrite: bool = False) -> int:
    """Write causal_norm/<case>/<file>.npy for every recording (idempotent). Returns files written."""
    from concurrent.futures import ProcessPoolExecutor

    todo = [(r.npy_path, float(r.sfreq)) for r in ds.recordings.itertuples()
            if overwrite or not causal_cache_path(r.npy_path).exists()]
    with ProcessPoolExecutor(max_workers=n_jobs) as pool:
        list(pool.map(_causal_worker, [t[0] for t in todo], [t[1] for t in todo], [clip] * len(todo)))
    return len(todo)


def _causal_worker(npy_path: str, sfreq: float, clip: float | None) -> None:
    out = causal_cache_path(npy_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_suffix(".tmp.npy")
    np.save(tmp, causal_normalise(np.load(npy_path), sfreq, clip))
    tmp.replace(out)                                   # atomic: no half-written cache files


class RecordingStore:
    """All recordings of the requested subjects, normalised and held in RAM.

    normalisation = "recording" (whole-recording robust statistics, the default of all models)
                  | "causal"    (past-only running statistics, cached by `build_causal_cache`)
    """

    def __init__(self, ds: ProcessedDataset, subjects: list[str], clip: float | None = 20.0,
                 normalisation: str = "recording"):
        if normalisation not in ("recording", "causal"):
            raise ValueError(f"unknown normalisation '{normalisation}'")
        self.recordings: list[Recording] = []
        rec = ds.recordings[ds.recordings["subject"].isin(subjects)].sort_values(["subject", "file"])
        for _, r in rec.iterrows():
            if normalisation == "causal":
                cp = causal_cache_path(r.npy_path)
                if not cp.exists():
                    raise FileNotFoundError(f"causal normalisation cache missing: {cp} "
                                            "(run build_causal_cache)")
                x = np.load(cp)
            else:
                stats = json.loads(Path(r.npy_path).with_suffix(".json").read_text())["stats"]
                x = robust_normalise(np.load(r.npy_path), stats["median"], stats["iqr"], clip)
            self.recordings.append(Recording(r.subject, r.file, float(r.sfreq), x, ds.seizures_of(r.file)))

    def by_subject(self, subjects: list[str]) -> list[int]:
        s = set(subjects)
        return [i for i, r in enumerate(self.recordings) if r.subject in s]

    def window(
        self, idx: int, start: int, n: int, ctx: int | None = None, align: str = "centre"
    ) -> np.ndarray:
        """Samples [start, start+n). With `ctx` > n, return `ctx` samples containing that target:
        centred on it (align="centre") or ending with it (align="end", past-only context);
        zero-padded (= channel median) beyond the recording edges."""
        x = self.recordings[idx].x
        if not ctx or ctx <= n:
            return x[:, start:start + n]
        return context_window(x, start, n, ctx, align)


# ----------------------------------------------------------------------------- long-context input
def input_samples(data_cfg: dict, sfreq: float) -> int:
    """Model input length in samples: `context_s` if configured (models that look before and/or
    after the labelled window), else `window_s`. A centred context is symmetric, so ctx - win is
    made even; a past-only (align "end") context needs no such rounding."""
    n_win = int(round(data_cfg["window_s"] * sfreq))
    ctx_s = data_cfg.get("context_s")
    if not ctx_s or ctx_s <= data_cfg["window_s"]:
        return n_win
    n_ctx = int(round(ctx_s * sfreq))
    if data_cfg.get("context_align", "centre") == "end":
        return n_ctx
    return n_ctx + ((n_ctx - n_win) % 2)


def _lead(n_win: int, n_ctx: int, align: str) -> int:
    """Samples of context before the target."""
    if align == "centre":
        return (n_ctx - n_win) // 2
    if align == "end":
        return n_ctx - n_win
    raise ValueError(f"unknown context alignment '{align}'")


def context_window(x: np.ndarray, start: int, n_win: int, n_ctx: int, align: str = "centre") -> np.ndarray:
    """[C, n_ctx] containing the target [start, start+n_win): centred on it, or (align="end")
    ending with it so that only past signal is used. Zero-padded outside the recording."""
    pad = _lead(n_win, n_ctx, align)
    a, b = start - pad, start - pad + n_ctx
    if a >= 0 and b <= x.shape[1]:
        return x[:, a:b]
    out = np.zeros((x.shape[0], n_ctx), dtype=x.dtype)
    sa, sb = max(a, 0), min(b, x.shape[1])
    if sb > sa:
        out[:, sa - a:sb - a] = x[:, sa:sb]
    return out


def pad_for_context(x: np.ndarray, n_win: int, n_ctx: int, align: str = "centre") -> np.ndarray:
    """Zero-pad a recording so that sliding n_ctx windows line up with sliding n_win targets."""
    if n_ctx <= n_win:
        return x
    pad = _lead(n_win, n_ctx, align)
    return np.pad(x, ((0, 0), (pad, n_ctx - n_win - pad)))


# ----------------------------------------------------------------------------- sampling
@dataclass
class EpochIndex:
    rec: np.ndarray      # recording index in the store
    start: np.ndarray    # start sample
    label: np.ndarray    # 0 / 1


def _positive_candidates(store: RecordingStore, rec_ids: list[int], win_s: float, overlap: float,
                         grid_s: float = 0.125, min_start_s: float = 0.0):
    """All (recording, start_sample) pairs on a fine grid whose window is ictal."""
    recs, starts, subj = [], [], []
    for i in rec_ids:
        r = store.recordings[i]
        for s, e in r.seizures:
            grid = np.arange(max(min_start_s, s - win_s), min(e, r.duration_s - win_s) + 1e-9, grid_s)
            ok = grid[overlap_fraction(grid, win_s, [(s, e)]) >= overlap]
            recs.append(np.full(len(ok), i))
            starts.append(np.round(ok * r.sfreq).astype(np.int64))
            subj += [r.subject] * len(ok)
    if not recs:
        return np.array([], int), np.array([], np.int64), np.array([], object)
    return np.concatenate(recs), np.concatenate(starts), np.array(subj, dtype=object)


def sample_epoch(store: RecordingStore, subjects: list[str], win_s: float, overlap: float,
                 n_pos: int, neg_ratio: float, subject_balanced: bool, rng: np.random.Generator,
                 min_start_s: float = 0.0) -> EpochIndex:
    """`min_start_s` > 0 (causal models): no target window starts before that time (prereg A1)."""
    rec_ids = store.by_subject(subjects)
    sf = store.recordings[rec_ids[0]].sfreq
    n_win = int(round(win_s * sf))

    # ---- positives (with replacement: short-seizure subjects are re-used with jitter)
    p_rec, p_start, p_subj = _positive_candidates(store, rec_ids, win_s, overlap, min_start_s=min_start_s)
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
        first = int(round(min_start_s * sf))
        starts = (first + rng.random(m) * np.maximum(n_samp - n_win - first, 0)).astype(np.int64)
        keep = np.array([
            n_samp[k] - n_win > first
            and overlap_fraction([st / sf], win_s, store.recordings[i].seizures)[0] < overlap
            for k, (i, st) in enumerate(zip(cand, starts, strict=True))])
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
