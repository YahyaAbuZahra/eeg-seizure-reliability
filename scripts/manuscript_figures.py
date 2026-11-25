"""Manuscript figures, drawn only from files inside the returned packages.

python scripts/manuscript_figures.py --root-v1 <paper-v1> --root-v11 <paper-v1.1> --root-v13 <paper-v1.3>
Writes docs/manuscript/figures/Fig*.png (300 dpi) and .pdf. Okabe-Ito colours (colour-blind safe).
"""

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.patches import FancyBboxPatch, Rectangle  # noqa: E402

HERE = Path(__file__).resolve().parents[1]
OUT = HERE / "docs" / "manuscript" / "figures"
OK = {
    "blue": "#0072B2",
    "orange": "#E69F00",
    "green": "#009E73",
    "vermillion": "#D55E00",
    "sky": "#56B4E9",
    "purple": "#CC79A7",
    "yellow": "#F0E442",
    "grey": "#6E6E6E",
    "ink": "#222222",
}
MODELS = [
    "cnn1d",
    "cnn1d_aug",
    "cnn1d_aug_mo",
    "eegnet",
    "ctx_cnn_4s",
    "ctx_cnn",
    "ctxtf_4s",
    "ctxtf_16s",
    "ctxtf_30s",
    "ctxtf_aug",
    "ctxtf_causal",
    "ctxtf_4s_causal",
]
OOD = [
    "shuffle",
    "band_stop[band=delta]",
    "band_stop[band=theta]",
    "band_stop[band=alpha]",
    "band_stop[band=beta]",
    "band_stop[band=gamma]",
    "gaussian[snr_db=10]",
    "gaussian[snr_db=0]",
]
OOD_LABEL = ["shuffle", "δ stop", "θ stop", "α stop", "β stop", "γ stop", "noise 10 dB", "noise 0 dB"]
COMP = {
    "C1": "ctxtf_aug − cnn1d_aug",
    "C2": "ctx_cnn − ctx_cnn_4s",
    "C3": "ctxtf_aug − ctxtf_4s",
    "C4": "ctxtf_aug − ctx_cnn",
    "C5": "ctxtf_4s − ctx_cnn_4s",
    "C6": "ctxtf_causal − ctxtf_4s_causal",
    "C7": "cnn1d_aug − cnn1d",
}

plt.rcParams.update(
    {
        "font.size": 8,
        "font.family": "DejaVu Sans",
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.edgecolor": "#888888",
        "axes.linewidth": 0.6,
        "xtick.color": "#444444",
        "ytick.color": "#444444",
        "axes.labelcolor": OK["ink"],
        "legend.frameon": False,
        "savefig.dpi": 300,
    }
)


def save(fig, name: str) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / f"{name}.png", bbox_inches="tight")
    fig.savefig(OUT / f"{name}.pdf", bbox_inches="tight")
    plt.close(fig)


def fmt_p(p: float) -> str:
    return "p = 1" if p >= 0.9995 else (f"p = {p:.3f}" if p >= 0.001 else f"p = {p:.1e}")


def fig1_method() -> None:
    fig, ax = plt.subplots(figsize=(7.2, 2.0))
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 30)
    ax.axis("off")
    boxes = [
        (
            0.5,
            "Preregistration",
            "internal, in git\ntags prereg-v1.0\u2013v1.5\nendpoints, families,\nclaim rule",
        ),
        (
            20.5,
            "Tagged pipeline",
            "12 models \u00d7 3 seeds\n5 subject-level folds\ngates stop\non any failure",
        ),
        (40.5, "Evaluation", "CHB-MIT, 23 subjects\nSiena, no retraining\nstress tests,\nIG and ablation"),
        (60.5, "Verification", "separate verifier\nfrozen outputs\nevery number\nchecked by script"),
        (80.5, "Claim rule", "Holm-significant\n+ same sign, 3 seeds\n+ same sign\non Siena*"),
    ]
    for x, title, body in boxes:
        ax.add_patch(
            FancyBboxPatch(
                (x, 3.5),
                18,
                24,
                boxstyle="round,pad=0.3,rounding_size=1.2",
                fc="#F2F5F9",
                ec=OK["blue"],
                lw=0.8,
            )
        )
        ax.text(x + 9, 23.5, title, ha="center", va="center", fontsize=7.2, weight="bold", color=OK["ink"])
        ax.text(x + 9, 12.5, body, ha="center", va="center", fontsize=6.3, color="#333333", linespacing=1.35)
    for x in (18.9, 38.9, 58.9, 78.9):
        ax.annotate(
            "",
            xy=(x + 1.6, 15.5),
            xytext=(x, 15.5),
            arrowprops={"arrowstyle": "-|>", "color": OK["grey"], "lw": 0.8, "mutation_scale": 7},
        )
    ax.text(
        0.5,
        -0.5,
        "* for C1, C3, C6. Post-hoc checks (D1\u2013D7, E1, G1) are labelled and support no claim.",
        fontsize=6.3,
        color="#555555",
    )
    save(fig, "Fig1_method")


def _forest(ax, t: pd.DataFrame, title: str, xlabel: str, claims: set) -> None:
    ids = list(COMP)
    t = t.set_index("id").loc[ids]
    y = np.arange(len(ids))[::-1]
    ax.axvline(0, color="#999999", lw=0.6, zorder=0)
    for yi, (cid, r) in zip(y, t.iterrows(), strict=True):
        col = OK["blue"] if cid in claims else (OK["grey"] if not r.significant_holm else OK["orange"])
        ax.plot([r.ci_low, r.ci_high], [yi, yi], color=col, lw=1.4, solid_capstyle="round")
        ax.plot(r.median_diff, yi, "o", ms=5, color=col, mec="white", mew=0.8, zorder=3)
        ax.text(
            1.02,
            yi,
            fmt_p(r.p_holm).replace("p =", "p(Holm) ="),
            transform=ax.get_yaxis_transform(),
            va="center",
            fontsize=6.5,
            color="#444444",
        )
    ax.set_yticks(y, [f"{c}  {COMP[c]}" for c in ids], fontsize=6.8)
    ax.set_xlabel(xlabel)
    ax.set_title(title, loc="left", fontsize=8.5, weight="bold")


def fig2_forest(v1: Path, v11: Path) -> None:
    f1 = pd.read_csv(v1 / "results/revision/tables/F1_primary.csv")
    f2 = pd.read_csv(v1 / "results/revision/tables/F2_secondary.csv")
    f2 = f2[(f2.metric == "window_auprc") & f2.id.isin(COMP)]
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.9), sharey=True)
    _forest(axes[0], f1, "a  Event F1 (primary)", "median paired difference (B − A)", set())
    _forest(axes[1], f2, "b  Window AUPRC (secondary)", "median paired difference (B − A)", {"C1", "C3"})
    axes[1].tick_params(labelleft=False)
    h = [
        plt.Line2D([], [], marker="o", ls="-", color=OK["blue"], label="claim"),
        plt.Line2D([], [], marker="o", ls="-", color=OK["orange"], label="Holm-significant, fails seed rule"),
        plt.Line2D([], [], marker="o", ls="-", color=OK["grey"], label="not significant"),
    ]
    fig.legend(handles=h, loc="lower center", ncol=3, bbox_to_anchor=(0.55, -0.14), fontsize=7)
    fig.subplots_adjust(wspace=0.38)
    save(fig, "Fig2_forest")


def fig3_siena(v1: Path, v13: Path) -> None:
    m = pd.read_csv(v1 / "results/revision/tables/main_table.csv").set_index("model")
    g = pd.read_csv(v13 / "results/revision/siena_g1/tables/g1_models_vs_prereg.csv").set_index("model")
    fig, ax = plt.subplots(figsize=(4.6, 3.4))
    y = np.arange(len(MODELS))[::-1]
    for yi, k in zip(y, MODELS, strict=True):
        a = m.loc[k, "seedavg_subjmean_event_f1"]
        b = g.loc[k, "seedavg_subjmean_event_f1_prereg"]
        c = g.loc[k, "seedavg_subjmean_event_f1_g1"]
        ax.plot([b, a], [yi, yi], color="#CCCCCC", lw=1.6, zorder=0)
        ax.plot(a, yi, "o", color=OK["blue"], ms=5, mec="white", mew=0.7)
        ax.plot(b, yi, "o", color=OK["vermillion"], ms=5, mec="white", mew=0.7)
        ax.plot(c, yi, "D", color=OK["vermillion"], ms=4, mfc="white", mew=1.0)
    ax.set_yticks(y, MODELS, fontsize=7)
    ax.set_xlabel("subject-mean event F1 (seed-averaged)")
    h = [
        plt.Line2D([], [], marker="o", ls="", color=OK["blue"], label="CHB-MIT (n = 23)"),
        plt.Line2D(
            [], [], marker="o", ls="", color=OK["vermillion"], label="Siena, as preregistered (40 seizures)"
        ),
        plt.Line2D(
            [],
            [],
            marker="D",
            ls="",
            mfc="white",
            color=OK["vermillion"],
            label="Siena, corrected (47 seizures, post hoc)",
        ),
    ]
    ax.legend(handles=h, loc="lower left", bbox_to_anchor=(0, 1.0), fontsize=6.8)
    save(fig, "Fig3_siena")


def fig4_heatmap(v1: Path, v11: Path) -> None:
    w = pd.read_csv(v1 / "results/revision/tables/F4_within_model.csv")
    w = w[w.metric == "d_auroc"]
    s = pd.read_csv(v1 / "results/revision/tables/stress_siena_descriptive.csv")
    cl = pd.read_csv(v11 / "results/revision/addendum/tables/d1_claims.csv")
    cl = cl[(cl.family == "F4-within") & (cl.metric == "d_auroc")]
    chb = w.pivot(index="model", columns="condition", values="median_diff").loc[MODELS, OOD]
    sie = s.pivot(index="model", columns="condition", values="mean_d_auroc").loc[MODELS, OOD]
    lim = 0.2
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.6), sharey=True)
    for ax, data, title in (
        (axes[0], chb, "a  CHB-MIT: median ΔAUROC (F4)"),
        (axes[1], sie, "b  Siena: mean ΔAUROC (descriptive)"),
    ):
        im = ax.imshow(data.values.clip(-lim, lim), cmap="RdBu", vmin=-lim, vmax=lim, aspect="auto")
        ax.set_xticks(range(len(OOD)), OOD_LABEL, rotation=45, ha="right", fontsize=6.8)
        ax.set_yticks(range(len(MODELS)), MODELS, fontsize=6.8)
        ax.set_title(title, loc="left", fontsize=8.5, weight="bold")
        for sp in ax.spines.values():
            sp.set_visible(False)
    for _, r in cl.iterrows():
        i, j = MODELS.index(r.id), OOD.index(r.condition)
        axes[0].add_patch(Rectangle((j - 0.5, i - 0.5), 1, 1, fill=False, ec=OK["ink"], lw=1.1))
    cb = fig.colorbar(im, ax=axes, shrink=0.75, pad=0.02)
    cb.set_label("ΔAUROC vs clean input (clipped at ±0.2)", fontsize=7)
    fig.text(
        0.01,
        -0.10,
        "Outlined: claims (Holm-significant, same sign in all seeds and on Siena).",
        fontsize=6.5,
        color="#555555",
    )
    save(fig, "Fig4_robustness")


def fig5_f5(v1: Path) -> None:
    d = pd.read_csv(v1 / "results/revision/f5/per_seizure.csv")
    d = d[d.included]
    r = pd.read_csv(v1 / "results/revision/tables/F5_hard_subjects.csv").iloc[0]
    rng = np.random.default_rng(0)
    fig, ax = plt.subplots(figsize=(3.6, 3.2))
    for x, flag, label in ((0, False, "detected by ≥ 1 model"), (1, True, "missed by all models")):
        v = d[d.missed_by_all_phase2 == flag]
        jit = x + rng.uniform(-0.16, 0.16, len(v))
        is12 = (v.subject == "chb12").to_numpy()
        ax.scatter(jit[~is12], v.delta_log_power[~is12], s=9, color=OK["grey"], alpha=0.55, lw=0)
        ax.scatter(jit[is12], v.delta_log_power[is12], s=11, color=OK["orange"], alpha=0.9, lw=0)
        q = v.delta_log_power.quantile([0.25, 0.5, 0.75])
        ax.plot([x - 0.28, x + 0.28], [q[0.5]] * 2, color=OK["ink"], lw=1.6)
        ax.plot([x, x], [q[0.25], q[0.75]], color=OK["ink"], lw=0.8)
        ax.text(
            x,
            ax.get_ylim()[0] if False else d.delta_log_power.min() - 0.35,
            f"{label}\n(n = {len(v)})",
            ha="center",
            va="top",
            fontsize=6.8,
        )
    ax.axhline(0, color="#BBBBBB", lw=0.6, zorder=0)
    ax.set_xticks([])
    ax.set_xlim(-0.6, 1.6)
    ax.set_ylabel("Δ log 0.5–8 Hz power, pre-ictal → ictal")
    ax.set_title(
        f"difference in means {r['diff']:.3f} [{r.ci_low:.3f}, {r.ci_high:.3f}]".replace("-", "\u2212"),
        fontsize=7.5,
        loc="left",
    )
    ax.scatter([], [], s=11, color=OK["orange"], label="chb12")
    ax.scatter([], [], s=9, color=OK["grey"], label="other subjects")
    ax.legend(loc="upper right", fontsize=6.8)
    save(fig, "Fig5_missed_seizures")


def figS1_seeds(v1: Path) -> None:
    t = pd.read_csv(v1 / "results/revision/tables/F1_per_seed.csv")
    fig, ax = plt.subplots(figsize=(4.8, 2.8))
    ids = list(COMP)
    y = np.arange(len(ids))[::-1]
    ax.axvline(0, color="#999999", lw=0.6, zorder=0)
    for seed, col, off in ((42, OK["blue"], 0.18), (43, OK["orange"], 0.0), (44, OK["green"], -0.18)):
        s = t[t.seed == seed].set_index("id").loc[ids]
        ax.plot(s.median_diff, y + off, "o", ms=4.5, color=col, label=f"seed {seed}", mec="white", mew=0.6)
    ax.set_yticks(y, [f"{c}  {COMP[c]}" for c in ids], fontsize=6.8)
    ax.set_xlabel("median paired difference in event F1, per seed (n = 23)")
    ax.legend(loc="center left", bbox_to_anchor=(0.02, 0.4), fontsize=6.8)
    save(fig, "FigS1_seeds")


def figS2_context(v1: Path) -> None:
    t = pd.read_csv(v1 / "results/revision/tables/context_curve.csv")
    fig, axes = plt.subplots(1, 4, figsize=(7.2, 2.0))
    for ax, k, lab in zip(
        axes,
        ["event_f1", "sensitivity", "fp_per_hour", "window_auprc"],
        ["event F1", "sensitivity", "FP/h", "window AUPRC"],
        strict=True,
    ):
        ax.errorbar(
            t.context_s,
            t[f"{k}_mean"],
            yerr=[t[f"{k}_mean"] - t[f"{k}_ci_low"], t[f"{k}_ci_high"] - t[f"{k}_mean"]],
            fmt="o-",
            color=OK["blue"],
            ms=4,
            lw=1,
            capsize=2,
            elinewidth=0.8,
        )
        ax.set_xticks(t.context_s)
        ax.set_xlabel("context (s)")
        ax.set_title(lab, fontsize=8, loc="left")
    fig.subplots_adjust(wspace=0.45)
    save(fig, "FigS2_context_curve")


def figS3_ig(v1: Path) -> None:
    ig = pd.read_csv(v1 / "results/revision/tables/ig_shares.csv")
    ig = ig[(ig.group == "ictal") & ig.model.isin(MODELS)].set_index("model")
    ab = pd.read_csv(v1 / "results/revision/tables/F4_within_model.csv")
    ab = ab[ab.metric == "d_auroc"]
    bands = {
        "delta": ("δ", OK["blue"]),
        "theta": ("θ", OK["sky"]),
        "alpha": ("α", OK["green"]),
        "beta": ("β", OK["orange"]),
        "gamma": ("γ", OK["vermillion"]),
    }
    fam = {m: ("o" if m.startswith("cnn1d") else "s" if m == "eegnet" else "^") for m in MODELS}
    fig, ax = plt.subplots(figsize=(4.6, 3.3))
    ax.axhline(0, color="#BBBBBB", lw=0.6, zorder=0)
    for b, (_lab, col) in bands.items():
        d = ab[ab.condition == f"band_stop[band={b}]"].set_index("model")
        for m in MODELS:
            ax.scatter(
                ig.loc[m, f"tgt_spec_{b}"],
                d.loc[m, "median_diff"],
                marker=fam[m],
                s=22,
                color=col,
                edgecolor="white",
                lw=0.4,
            )
    hb = [plt.Line2D([], [], marker="o", ls="", color=c, label=lab) for lab, c in bands.values()]
    hf = [
        plt.Line2D([], [], marker=mk, ls="", color=OK["grey"], label=lab)
        for mk, lab in (("o", "CNN1D"), ("s", "EEGNet"), ("^", "conv encoder ± Transformer"))
    ]
    ax.legend(handles=hb + hf, loc="upper left", bbox_to_anchor=(1.01, 1.0), fontsize=6.5)
    ax.set_xlabel("IG share of ictal attribution (4 s target)")
    ax.set_ylabel("band-stop median ΔAUROC")
    save(fig, "FigS3_ig_vs_ablation")


def main() -> None:
    ap = argparse.ArgumentParser()
    for k in ("v1", "v11", "v13"):
        ap.add_argument(f"--root-{k}", type=Path, required=True)
    a = ap.parse_args()
    fig1_method()
    fig2_forest(a.root_v1, a.root_v11)
    fig3_siena(a.root_v1, a.root_v13)
    fig4_heatmap(a.root_v1, a.root_v11)
    fig5_f5(a.root_v1)
    figS1_seeds(a.root_v1)
    figS2_context(a.root_v1)
    figS3_ig(a.root_v1)
    print(json.dumps(sorted(p.name for p in OUT.glob("*.png"))))


if __name__ == "__main__":
    main()
