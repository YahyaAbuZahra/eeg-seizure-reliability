"""Model registry. All models take x of shape [batch, channels, samples] and return logits [batch]."""

from __future__ import annotations

from .cnn1d import CNN1D
from .ctx_transformer import CtxTransformer
from .eegnet import EEGNet


def _ctx_cnn(**kw):
    """Conv encoder of CtxTransformer with the same head, without the Transformer (prereg C2/C4/C5)."""
    return CtxTransformer(transformer=False, **kw)


REGISTRY = {"cnn1d": CNN1D, "eegnet": EEGNet, "ctx_transformer": CtxTransformer, "ctx_cnn": _ctx_cnn}


def build_model(name: str, n_channels: int, n_samples: int, sfreq: float, **params):
    if name not in REGISTRY:
        raise KeyError(f"unknown model '{name}', choose from {sorted(REGISTRY)}")
    return REGISTRY[name](n_channels=n_channels, n_samples=n_samples, sfreq=sfreq, **params)
