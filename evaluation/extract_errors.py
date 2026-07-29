"""Extract FP/FN report ids and the offending sentence ids for two models,
across all 10 outer folds of results_nested_cv_sentence_report_or_fixedhp/."""
import os
import pandas as pd

# Repository root that contains the results_* folders. Override with CMV_ROOT.
ROOT = os.environ.get("CMV_ROOT", ".")
BASE = os.path.join(ROOT, "results_nested_cv_sentence_report_or_fixedhp", "error_analysis")
MODELS = ["BioClinicalBERT", "Clinical_ModernBERT"]
FOLDS = list(range(1, 11))


def collect(model: str):
    rep_rows = []
    sent_rows = []
    for f in FOLDS:
        rep_path = f"{BASE}/{model}_outer{f}_test_REPORT_errors_FULLROW.csv"
        sent_path = f"{BASE}/{model}_outer{f}_test_SENTENCE_predictions_FULLROW.csv"
        if not os.path.exists(rep_path):
            continue
        rep = pd.read_csv(rep_path, dtype={"order_id": str})
        if rep.empty:
            continue
        sent_all = pd.read_csv(sent_path, dtype={"order_id": str})
        for _, r in rep.iterrows():
            err = r["error_type"]
            oid = r["order_id"]
            y_true = int(r["y_true"])
            y_pred = int(r["y_pred"])
            prob_pos = float(r["prob_pos"])
            rep_rows.append({
                "model": model,
                "fold": f,
                "order_id": oid,
                "orig_index": r["orig_index"],
                "y_true": y_true,
                "y_pred": y_pred,
                "prob_pos_report": round(prob_pos, 4),
                "error_type": err,
            })
            # Find offending sentences in this report
            srep = sent_all[sent_all["order_id"] == oid].copy()
            if err == "FP":
                offending = srep[(srep["y_true_sent"] == 0) & (srep["y_pred_sent"] == 1)]
                kind = "sent_FP"
            else:  # FN
                offending = srep[(srep["y_true_sent"] == 1) & (srep["y_pred_sent"] == 0)]
                kind = "sent_FN"
            for _, s in offending.iterrows():
                sent_rows.append({
                    "model": model,
                    "fold": f,
                    "order_id": oid,
                    "report_error_type": err,
                    "sent_error_type": kind,
                    "sentence_number": int(s.get("sentence_number", s["orig_sent_index"])),
                    "orig_sent_index": int(s["orig_sent_index"]),
                    "y_sent_true": int(s["y_true_sent"]),
                    "y_sent_pred": int(s["y_pred_sent"]),
                    "prob_pos_sent": round(float(s["prob_pos_sent"]), 4),
                    "sentence_text": str(s["clean_text"])[:240],
                })
    return pd.DataFrame(rep_rows), pd.DataFrame(sent_rows)


for m in MODELS:
    rep_df, sent_df = collect(m)
    rep_out = os.path.join(ROOT, f"errors_{m}_report.csv")
    sent_out = os.path.join(ROOT, f"errors_{m}_sentence.csv")
    rep_df.to_csv(rep_out, index=False)
    sent_df.to_csv(sent_out, index=False)
    n_fp = (rep_df["error_type"] == "FP").sum()
    n_fn = (rep_df["error_type"] == "FN").sum()
    print(f"\n=== {m} ===")
    print(f"report errors: FP={n_fp}, FN={n_fn}, total={len(rep_df)}")
    print(f"sentence-level offending rows: {len(sent_df)}")
    print(f"  wrote: {rep_out}")
    print(f"  wrote: {sent_out}")
