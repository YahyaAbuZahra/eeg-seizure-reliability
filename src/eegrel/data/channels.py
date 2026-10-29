"""Channel-label handling for CHB-MIT bipolar recordings."""

from __future__ import annotations

import re
from collections import Counter
from pathlib import Path


def read_edf_labels(path: str | Path) -> list[str]:
    """Read the raw channel labels straight from the EDF header.

    We do NOT rely on MNE for this: MNE silently renames duplicates
    (e.g. T8-P8 -> T8-P8-0 / T8-P8-1), which would hide exactly the kind of
    problem the audit is meant to reveal.
    EDF header layout: 256-byte fixed part, number of signals (ns) at bytes
    252-256, then ns x 16-byte labels.
    """
    with open(path, "rb") as f:
        head = f.read(256)
        ns = int(head[252:256].decode("ascii").strip())
        labels = f.read(16 * ns).decode("latin-1")
    return [labels[i * 16:(i + 1) * 16].strip() for i in range(ns)]


def normalize_label(label: str) -> str:
    """Upper-case, drop 'EEG ' prefix and spaces: 'EEG Fp1-F7' -> 'FP1-F7'."""
    s = label.upper().strip()
    s = re.sub(r"^EEG\s+", "", s)
    return s.replace(" ", "")


def classify_label(label: str, canonical: set[str], non_eeg_patterns: list[str]) -> str:
    n = normalize_label(label)
    if n in canonical:
        return "canonical"
    for pat in non_eeg_patterns:
        if re.search(pat, n):
            return "non_eeg"
    return "other"


def duplicates(labels: list[str]) -> list[str]:
    c = Counter(normalize_label(x) for x in labels)
    return sorted(k for k, v in c.items() if v > 1 and not re.fullmatch(r"[-.]*", k))
