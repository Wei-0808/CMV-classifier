#!/usr/bin/env python3
"""
Report-level ROC curves, faceted Direct (left) vs 2-step (right).

Each panel overlays the four encoder models so you can compare WITHIN a training
paradigm. Curves are computed on the POOLED 10-fold outer-CV test predictions
(every report appears in exactly one outer test fold -> 279 unique reports,
52 positive / 227 negative).

Report-level score per method:
  - Direct : the report-level softmax prob_pos saved by cmv_cv.py
             (results_nested_cv/error_analysis/*_test_predictions_FULLROW.csv).
  - 2-step : sentence-level prob_pos_sent MAX-POOLED over the sentences of a
             report (OR rule), from
             results_nested_cv_sentence_report_or_fixedhp/error_analysis/
             *_test_SENTENCE_predictions_FULLROW.csv.

AUROC point estimate + 95% CI via a label-stratified bootstrap over the 279
reports (resample the 52 positives and 227 negatives separately, with
replacement). After report-level aggregation each report is one independent
unit, so a plain stratified bootstrap is appropriate here (the sentence-level
non-independence is already collapsed by the max-pool).

Outputs:
  roc_facet_direct_vs_2step.png / .pdf
  roc_auroc_values.csv   (AUROC + 95% CI per model x method)
"""

import glob
import os

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.stats import rankdata

# Repository root that contains the results_* folders produced by the training
# scripts. Override with:  export CMV_ROOT=/path/to/repo
ROOT = os.environ.get("CMV_ROOT", ".")
DIRECT_DIR = f"{ROOT}/results_nested_cv/error_analysis"
STEP2_DIR = f"{ROOT}/results_nested_cv_sentence_report_or_fixedhp/error_analysis"

MODELS = ["BioMed-RoBERTa", "BioClinicalBERT", "Clinical_ModernBERT", "ClinicalBERT"]
COLORS = {
    "BioMed-RoBERTa": "#1f77b4",
    "BioClinicalBERT": "#d62728",
    "Clinical_ModernBERT": "#2ca02c",
    "ClinicalBERT": "#9467bd",
}

B = 10000          # bootstrap resamples
CI = (2.5, 97.5)
SEED = 42
N_REPORTS, N_POS, N_NEG = 279, 52, 227   # correctness guards


# ----------------------------------------------------------------------------- #
# data loading: both methods -> one row per report (order_id, y, score)
# ----------------------------------------------------------------------------- #
def load_direct(model):
    files = sorted(glob.glob(f"{DIRECT_DIR}/{model}_outer*_test_predictions_FULLROW.csv"))
    if len(files) != 10:
        raise FileNotFoundError(f"[Direct] {model}: expected 10 folds, found {len(files)}")
    df = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)
    out = pd.DataFrame({
        "order_id": df["order_id"].astype(str),
        "y": df["y_true"].astype(int),
        "score": df["prob_pos"].astype(float),
    })
    return out


def load_2step(model):
    files = sorted(glob.glob(f"{STEP2_DIR}/{model}_outer*_test_SENTENCE_predictions_FULLROW.csv"))
    if len(files) != 10:
        raise FileNotFoundError(f"[2-step] {model}: expected 10 folds, found {len(files)}")
    df = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)
    df = df.assign(
        order_id=df["order_id"].astype(str),
        y_report=df["y_report"].astype(int),
        prob_pos_sent=df["prob_pos_sent"].astype(float),
    )
    # max-pool the sentence prob over each report (OR rule)
    rep = df.groupby("order_id").agg(
        y=("y_report", "first"),
        score=("prob_pos_sent", "max"),
    ).reset_index()
    return rep[["order_id", "y", "score"]]


def check_counts(df, tag):
    n, npos, nneg = len(df), int((df.y == 1).sum()), int((df.y == 0).sum())
    if (n, npos, nneg) != (N_REPORTS, N_POS, N_NEG):
        raise ValueError(f"{tag}: got n={n} pos={npos} neg={nneg}, "
                         f"expected {N_REPORTS}/{N_POS}/{N_NEG}")


# ----------------------------------------------------------------------------- #
# AUROC = Mann-Whitney U statistic (rank based, ties -> 0.5 automatically)
# ----------------------------------------------------------------------------- #
def auroc(y, score):
    y = np.asarray(y)
    score = np.asarray(score, dtype=float)
    n_pos = int(y.sum())
    n_neg = len(y) - n_pos
    if n_pos == 0 or n_neg == 0:
        return np.nan
    r = rankdata(score)               # average ranks handle ties correctly
    return (r[y == 1].sum() - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg)


def roc_curve_points(y, score):
    """FPR, TPR sweeping every distinct score threshold (high -> low)."""
    y = np.asarray(y)
    score = np.asarray(score, dtype=float)
    order = np.argsort(-score, kind="mergesort")
    y = y[order]
    P, N = int(y.sum()), int((y == 0).sum())
    tps = np.cumsum(y == 1)
    fps = np.cumsum(y == 0)
    tpr = np.concatenate([[0.0], tps / P])
    fpr = np.concatenate([[0.0], fps / N])
    return fpr, tpr


def bootstrap_ci(y, score, rng):
    y = np.asarray(y)
    score = np.asarray(score, dtype=float)
    pos_idx = np.where(y == 1)[0]
    neg_idx = np.where(y == 0)[0]
    aucs = np.empty(B)
    for b in range(B):
        ip = rng.choice(pos_idx, size=len(pos_idx), replace=True)
        ino = rng.choice(neg_idx, size=len(neg_idx), replace=True)
        idx = np.concatenate([ip, ino])
        aucs[b] = auroc(y[idx], score[idx])
    return tuple(np.percentile(aucs, CI))


# ----------------------------------------------------------------------------- #
# main
# ----------------------------------------------------------------------------- #
def main():
    rng = np.random.default_rng(SEED)
    methods = [("Direct", load_direct), ("2-step", load_2step)]

    results = {}     # (method, model) -> dict
    for method, loader in methods:
        for model in MODELS:
            df = loader(model)
            check_counts(df, f"{method}/{model}")
            point = auroc(df.y.values, df.score.values)
            lo, hi = bootstrap_ci(df.y.values, df.score.values, rng)
            fpr, tpr = roc_curve_points(df.y.values, df.score.values)
            results[(method, model)] = dict(auc=point, lo=lo, hi=hi, fpr=fpr, tpr=tpr)
            print(f"{method:<7} {model:<22} AUROC={point:.3f} [{lo:.3f}, {hi:.3f}]")

    # ---- faceted plot ----------------------------------------------------- #
    fig, axes = plt.subplots(1, 2, figsize=(12, 5.6), sharex=True, sharey=True)
    panel_titles = {
        "Direct": "Fine-tuning (Direct)",
        "2-step": "Fine-tuning (2-step)",
    }
    for ax, method in zip(axes, ["Direct", "2-step"]):
        # legend ordered by descending AUROC within the panel
        ordered = sorted(MODELS, key=lambda m: -results[(method, m)]["auc"])
        for model in ordered:
            r = results[(method, model)]
            ax.plot(r["fpr"], r["tpr"], color=COLORS[model], lw=1.9,
                    label=f"{model}  (AUROC={r['auc']:.3f} [{r['lo']:.3f}, {r['hi']:.3f}])")
        ax.plot([0, 1], [0, 1], ls="--", color="0.6", lw=1, zorder=0)
        ax.set_xlim(-0.01, 1.01)
        ax.set_ylim(-0.01, 1.01)
        ax.set_xlabel("False Positive Rate (1 − Specificity)", fontsize=15)
        ax.set_title(panel_titles[method], fontsize=15)
        ax.tick_params(axis="both", labelsize=12)
        ax.legend(loc="lower right", fontsize=10.5, frameon=True, framealpha=0.9)
        ax.grid(alpha=0.25)
    axes[0].set_ylabel("True Positive Rate (Sensitivity)", fontsize=15)
    fig.tight_layout()
    fig.subplots_adjust(wspace=0.06)

    png = f"{ROOT}/roc_facet_direct_vs_2step.png"
    pdf = f"{ROOT}/roc_facet_direct_vs_2step.pdf"
    fig.savefig(png, dpi=300, bbox_inches="tight")
    fig.savefig(pdf, bbox_inches="tight")
    print(f"\nsaved -> {png}")
    print(f"saved -> {pdf}")

    # ---- AUROC table ------------------------------------------------------ #
    rows = [dict(method=m, model=mod,
                 auroc=round(results[(m, mod)]["auc"], 4),
                 auroc_ci_lo=round(results[(m, mod)]["lo"], 4),
                 auroc_ci_hi=round(results[(m, mod)]["hi"], 4))
            for m, _ in methods for mod in MODELS]
    csv = f"{ROOT}/roc_auroc_values.csv"
    pd.DataFrame(rows).to_csv(csv, index=False)
    print(f"saved -> {csv}")
    print(f"\nB={B} stratified bootstrap, seed={SEED}")


if __name__ == "__main__":
    main()
