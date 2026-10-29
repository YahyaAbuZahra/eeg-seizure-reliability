"""PyTorch side of the lab: load fold models once, score perturbed recordings, explain windows.

Kept separate from `service.py` so the service (and its tests) never import torch.
"""

from __future__ import annotations

import threading
from pathlib import Path

import numpy as np
import torch

from ..data.windows import Recording
from ..explain.attribution import integrated_gradients, spectral_share
from ..robustness.stress import _ListStore, load_fold_model
from ..training.train import predict


class ModelRunner:
    def __init__(self, device: str = "cpu", ig_steps: int = 64):
        self.device = torch.device(device if (device == "cpu" or torch.cuda.is_available()) else "cpu")
        self.ig_steps = ig_steps
        self._models: dict[tuple[str, int], torch.nn.Module] = {}
        self._lock = threading.Lock()          # one inference at a time on the device

    def _model(self, run: str, fold: int, fold_dir: Path, cfg: dict, n_ch: int, sfreq: float):
        key = (run, fold)
        if key not in self._models:
            n_win = int(round(cfg["data"]["window_s"] * sfreq))
            self._models[key] = load_fold_model(Path(fold_dir), cfg, n_ch, n_win, sfreq, self.device)
        return self._models[key]

    def predict(self, run: str, fold: int, fold_dir: Path, cfg: dict, x_norm: np.ndarray, sfreq: float
                ) -> tuple[np.ndarray, np.ndarray]:
        """Sliding-window probabilities with the same step / batch / AMP settings as the test set."""
        d, ev = cfg["data"], cfg["eval"]
        with self._lock:
            model = self._model(run, fold, fold_dir, cfg, x_norm.shape[0], sfreq)
            rec = Recording("?", "?", sfreq, np.ascontiguousarray(x_norm, dtype=np.float32), [])
            amp = cfg["optim"].get("amp") == "bf16" and self.device.type == "cuda"
            p = predict(model, _ListStore([rec]), [0], d["window_s"], ev["test_step_s"], d["label_overlap"],
                        self.device, ev["batch_size"], amp, d.get("context_s"))[0]
        return p.starts_s, p.probs

    def explain(self, run: str, fold: int, fold_dir: Path, cfg: dict, window: np.ndarray, sfreq: float
                ) -> dict:
        """Integrated Gradients of the logit for one window [C, T]."""
        with self._lock:
            model = self._model(run, fold, fold_dir, cfg, window.shape[0], sfreq)
            x = torch.from_numpy(np.ascontiguousarray(window, dtype=np.float32))[None].to(self.device)
            attr, err = integrated_gradients(model, x, steps=self.ig_steps)
            with torch.no_grad():
                prob = float(torch.sigmoid(model(x).float())[0])
        a = attr.cpu().numpy()
        return {"attribution": a[0], "prob": prob, "completeness_error": float(err[0]),
                "spectral": {k: float(v[0]) for k, v in spectral_share(a, sfreq).items()}}
