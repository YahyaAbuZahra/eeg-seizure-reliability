"""Registry of every model and run in the preregistration (v1.2, §4).

A *model* is a preregistered ID (e.g. `ctxtf_aug`); a *run* is one model trained with one seed,
named `<config run_name>_s<seed>`. Legacy runs are the five seed-42 runs of the audit.
"""

from __future__ import annotations

from dataclasses import dataclass

SEEDS = (42, 43, 44)
FOLDS = (0, 1, 2, 3, 4)


@dataclass(frozen=True)
class ModelSpec:
    id: str
    config: str
    phase: str
    context_s: float  # input length in seconds (4 = no context)
    causal: bool = False
    # estimated wall minutes per fold under the measured load (5 jobs on 2 GPUs), see Phase 0 App. B
    est_train_min: float = 8.0
    est_stress_min: float = 20.0
    est_ig_min: float = 10.0
    est_siena_min: float = 2.0  # inference of one fold model on all Siena recordings
    est_siena_stress_min: float = 10.0  # 20 conditions, one fold model, all Siena recordings
    gpu_gb: float = 4.0  # memory needed per job

    def run(self, seed: int, run_name: str) -> str:
        return f"{run_name}_s{seed}"


def _heavy(id_, config, phase, ctx, train, causal=False):
    f = ctx / 60.0
    return ModelSpec(
        id_,
        config,
        phase,
        ctx,
        causal,
        est_train_min=train,
        est_stress_min=150 * f,
        est_ig_min=80 * f,
        est_siena_min=8 * f,
        est_siena_stress_min=100 * f,
        gpu_gb=10.0,
    )


MODELS: dict[str, ModelSpec] = {
    m.id: m
    for m in [
        ModelSpec("cnn1d", "configs/train.yaml", "2", 4.0, est_train_min=7),
        ModelSpec("cnn1d_aug", "configs/train_cnn1d_aug.yaml", "2", 4.0, est_train_min=7),
        ModelSpec("eegnet", "configs/train_eegnet.yaml", "2", 4.0, est_train_min=7),
        _heavy("ctxtf_aug", "configs/train_ctx_transformer.yaml", "2", 60.0, 53),
        _heavy("ctx_cnn", "configs/train_ctx_cnn.yaml", "3.1", 60.0, 45),
        ModelSpec("ctx_cnn_4s", "configs/train_ctx_cnn_4s.yaml", "3", 4.0),
        ModelSpec("ctxtf_4s", "configs/train_ctxtf_4s.yaml", "3.2", 4.0),
        _heavy("ctxtf_causal", "configs/train_ctxtf_causal.yaml", "3.3", 60.0, 55, causal=True),
        ModelSpec("ctxtf_4s_causal", "configs/train_ctxtf_4s_causal.yaml", "3.3", 4.0, causal=True),
        ModelSpec("cnn1d_aug_mo", "configs/train_cnn1d_aug_mo.yaml", "3.4", 4.0),
        _heavy("ctxtf_16s", "configs/train_ctxtf_16s.yaml", "3.5", 16.0, 20),
        _heavy("ctxtf_30s", "configs/train_ctxtf_30s.yaml", "3.5", 30.0, 30),
    ]
}
PHASE2 = ("cnn1d", "cnn1d_aug", "eegnet", "ctxtf_aug")
PHASE3 = (
    "ctx_cnn",
    "ctx_cnn_4s",
    "ctxtf_4s",
    "ctxtf_causal",
    "ctxtf_4s_causal",
    "cnn1d_aug_mo",
    "ctxtf_16s",
    "ctxtf_30s",
)
ALL_MODELS = PHASE2 + PHASE3

# legacy seed-42 runs of the audit (Phase 1 re-evaluation; aug_w8 only exists as legacy)
LEGACY = {
    "cnn1d": "cnn1d_bp0.5-45",
    "eegnet": "eegnet_bp0.5-45",
    "cnn1d_aug": "cnn1d_aug_bp0.5-45",
    "cnn1d_aug_w8": "cnn1d_aug_w8_bp0.5-45",
    "ctxtf_aug": "ctxtf_aug_bp0.5-45",
}
LEGACY_CONFIGS = {
    "cnn1d": "configs/train.yaml",
    "eegnet": "configs/train_eegnet.yaml",
    "cnn1d_aug": "configs/train_cnn1d_aug.yaml",
    "cnn1d_aug_w8": "configs/train_cnn1d_aug_w8.yaml",
    "ctxtf_aug": "configs/train_ctx_transformer.yaml",
}

# comparison families (prereg §7, v1.1/v1.2): (id, B, A) meaning B - A
F1 = (
    ("C1", "ctxtf_aug", "cnn1d_aug"),
    ("C2", "ctx_cnn", "ctx_cnn_4s"),
    ("C3", "ctxtf_aug", "ctxtf_4s"),
    ("C4", "ctxtf_aug", "ctx_cnn"),
    ("C5", "ctxtf_4s", "ctx_cnn_4s"),
    ("C6", "ctxtf_causal", "ctxtf_4s_causal"),
    ("C7", "cnn1d_aug", "cnn1d"),
)
S1 = ("S1", "ctxtf_causal", "ctxtf_aug")
F2_METRICS = ("sensitivity", "fp_per_hour", "sens_at_0.25fph", "window_auprc")
F3 = ("C1", "C3", "C6")
CONTEXT_CURVE = (("ctxtf_4s", 4), ("ctxtf_16s", 16), ("ctxtf_30s", 30), ("ctxtf_aug", 60))
OOD_CONDITIONS = (
    "shuffle",
    "band_stop[band=delta]",
    "band_stop[band=theta]",
    "band_stop[band=alpha]",
    "band_stop[band=beta]",
    "band_stop[band=gamma]",
    "gaussian[snr_db=10]",
    "gaussian[snr_db=0]",
)
EVALUABLE_FROM_S = 300.0


def comparison_models(cid: str) -> tuple[str, str]:
    for c, b, a in F1 + (S1,):
        if c == cid:
            return b, a
    raise KeyError(cid)
