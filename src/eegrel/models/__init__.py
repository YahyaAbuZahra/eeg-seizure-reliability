"""Model registry. All models take x of shape [batch, channels, samples] and return logits [batch]."""

from __future__ import annotations

from .cnn1d import CNN1D
from .ctx_transformer import CtxTransformer
from .eegnet import EEGNet

REGISTRY = {"cnn1d": CNN1D, "eegnet": EEGNet, "ctx_transformer": CtxTransformer}


def build_model(name: str, n_channels: int, n_samples: int, sfreq: float, **params):
    if name not in REGISTRY:
        raise KeyError(f"unknown model '{name}', choose from {sorted(REGISTRY)}")
    return REGISTRY[name](n_channels=n_channels, n_samples=n_samples, sfreq=sfreq, **params)
