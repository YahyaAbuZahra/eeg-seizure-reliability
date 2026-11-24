"""Derived tables for the manuscript, computed only from files inside the returned packages.

python scripts/derived_tables.py --root-v1 <unpacked paper-v1> --root-v11 <unpacked paper-v1.1>
Writes docs/manuscript/derived/*.csv. Reads; never writes into the packages.

d4_replicate_summary.csv — ctxtf_aug and cnn1d_aug, same-seed runs (legacy, s42, r1[, r2]):
pooled seizures detected, pooled false alarms, subject-mean event F1 and FP/h (CHB-MIT test).
"""

import argparse
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parents[1]
OUT = HERE / "docs" / "manuscript" / "derived"
RUNS = {  # model -> [(variant, package, path of the run folder inside it)]
    "ctxtf_aug": [
        ("legacy", "v1", "results/revision/rescore/ctxtf_aug_bp0.5-45"),
        ("s42", "v1", "results/revision/rescore/ctxtf_aug_bp0.5-45_s42"),
        ("r1", "v11", "results/revision/addendum/d4/ctxtf_aug_bp0.5-45_s42r1"),
        ("r2", "v11", "results/revision/addendum/d4/ctxtf_aug_bp0.5-45_s42r2"),
    ],
    "cnn1d_aug": [
        ("legacy", "v1", "results/revision/rescore/cnn1d_aug_bp0.5-45"),
        ("s42", "v1", "results/revision/rescore/cnn1d_aug_bp0.5-45_s42"),
        ("r1", "v11", "results/revision/addendum/d4/cnn1d_aug_bp0.5-45_s42r1"),
    ],
}


def replicate_summary(roots: dict[str, Path]) -> pd.DataFrame:
    rows = []
    for model, runs in RUNS.items():
        for variant, pkg, rel in runs:
            d = roots[pkg] / rel
            subj = pd.read_csv(d / "per_subject_test.csv")
            seiz = pd.read_csv(d / "per_seizure_test.csv")
            rows.append(
                {
                    "model": model,
                    "variant": variant,
                    "tag": "paper-v1" if pkg == "v1" else "paper-v1.1",
                    "source": rel,
                    "n_subjects": len(subj),
                    "n_seizures": len(seiz),
                    "seizures_detected": int(seiz["detected"].astype(bool).sum()),
                    "false_alarms_pooled": int(subj["false_alarms"].sum()),
                    "event_f1_subject_mean": float(subj["event_f1"].mean()),
                    "fp_per_hour_subject_mean": float(subj["fp_per_hour"].mean()),
                }
            )
    return pd.DataFrame(rows)


CONFIGS = {
    "cnn1d": "train.yaml",
    "cnn1d_aug": "train_cnn1d_aug.yaml",
    "eegnet": "train_eegnet.yaml",
    "cnn1d_aug_mo": "train_cnn1d_aug_mo.yaml",
    "ctx_cnn_4s": "train_ctx_cnn_4s.yaml",
    "ctx_cnn": "train_ctx_cnn.yaml",
    "ctxtf_4s": "train_ctxtf_4s.yaml",
    "ctxtf_aug": "train_ctx_transformer.yaml",
    "ctxtf_16s": "train_ctxtf_16s.yaml",
    "ctxtf_30s": "train_ctxtf_30s.yaml",
    "ctxtf_causal": "train_ctxtf_causal.yaml",
    "ctxtf_4s_causal": "train_ctxtf_4s_causal.yaml",
}


def model_sizes() -> pd.DataFrame:
    """Trainable parameters of every model, built from its config at this commit (18 channels, 256 Hz)."""
    import yaml

    from eegrel.models import build_model

    rows = []
    for model, cfg_name in CONFIGS.items():
        cfg = yaml.safe_load((HERE / "configs" / cfg_name).read_text())
        ctx = float(cfg["data"].get("context_s") or cfg["data"].get("window_s", 4.0))
        net = build_model(
            cfg["model"]["name"], 18, int(round(ctx * 256)), 256.0, **(cfg["model"].get("params") or {})
        )
        rows.append(
            {
                "model": model,
                "config": cfg_name,
                "input_s": ctx,
                "parameters": sum(p.numel() for p in net.parameters() if p.requires_grad),
            }
        )
    return pd.DataFrame(rows)


def validation_recurrence(root_v1: Path) -> pd.DataFrame:
    """How often each subject is a validation subject across the 5 folds (paper-v1 split snapshot)."""
    import json

    folds = json.loads((root_v1 / "results/revision/final_snapshot.json").read_text())["splits"]["content"][
        "folds"
    ]
    n = pd.Series([s for f in folds for s in f["val"]]).value_counts()
    return n.rename_axis("subject").reset_index(name="folds_as_validation")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root-v1", type=Path, required=True)
    ap.add_argument("--root-v11", type=Path, required=True)
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    t = replicate_summary({"v1": a.root_v1, "v11": a.root_v11})
    t.to_csv(OUT / "d4_replicate_summary.csv", index=False)
    print(t.to_string(index=False))
    v = validation_recurrence(a.root_v1)
    v.to_csv(OUT / "validation_recurrence.csv", index=False)
    m = model_sizes()
    m.to_csv(OUT / "model_sizes.csv", index=False)
    print(m.to_string(index=False))


if __name__ == "__main__":
    main()
