"""Read access to the output of step 04 (data/processed/<tag>/)."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd


@dataclass
class ProcessedDataset:
    root: Path
    recordings: pd.DataFrame     # one row per usable recording
    seizures: pd.DataFrame       # one row per seizure
    channels: list[str]

    @classmethod
    def load(cls, root: str | Path) -> ProcessedDataset:
        root = Path(root)
        rec = pd.read_csv(root / "recordings.csv")
        rec = rec[rec["status"].isin(["ok", "cached"])].reset_index(drop=True)
        sz = pd.read_csv(root / "seizures.csv")
        chans = json.loads((root / "channels.json").read_text())
        return cls(root, rec, sz, chans)

    @property
    def subjects(self) -> list[str]:
        return sorted(self.recordings["subject"].unique())

    def signal(self, file: str, mmap: bool = True) -> np.ndarray:
        """Continuous array [n_channels, n_samples] in uV (memory-mapped by default)."""
        path = self.recordings.loc[self.recordings["file"] == file, "npy_path"].item()
        return np.load(path, mmap_mode="r" if mmap else None)

    def seizures_of(self, file: str) -> list[tuple[float, float]]:
        s = self.seizures[self.seizures["file"] == file]
        return list(zip(s["start_s"].astype(float), s["end_s"].astype(float), strict=True))

    def sfreq(self, file: str) -> float:
        return float(self.recordings.loc[self.recordings["file"] == file, "sfreq"].item())
