"""pin_gpu hides every other GPU (shared server: GPUs 0-3 belong to other users)."""

from eegrel.gpu import pin_gpu


def test_pin_gpu(monkeypatch):
    monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)
    assert pin_gpu("4") == "cuda:0"
    import os
    assert os.environ["CUDA_VISIBLE_DEVICES"] == "4"
    assert pin_gpu(5) == "cuda:0" and os.environ["CUDA_VISIBLE_DEVICES"] == "5"
    assert pin_gpu("cpu") == "cpu" and os.environ["CUDA_VISIBLE_DEVICES"] == ""
