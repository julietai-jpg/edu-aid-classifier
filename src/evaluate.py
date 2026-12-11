"""Evaluate every method on the held-out 2024 test set.

Run once, after all choices were made with cross-validation on 2019-2023.

Usage:  python src/evaluate.py
Output:
  results/test_metrics.csv       macro-F1 / accuracy / per-class F1, all test + subsets
  results/bootstrap.json         95% CIs and paired differences vs. keyword rules
  results/confusion_<m>.csv      confusion matrices (rows = donor label)
  results/calibration.json       expected calibration error (confidence vs. accuracy)
  results/coverage_<m>.csv       accuracy if only confident predictions are auto-labelled
  results/peace_corps.json       error analysis: one donor's change in coding (see webpage)
  results/top_words.json         strongest words per class (Model A)
  results/test_predictions.csv   every test prediction
  results/error_review.csv       50 random Model A errors for manual review
  docs/results.js                the same numbers, loaded by the webpage
"""
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score

import models
import rules

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"
LABELS = [111, 112, 113, 114]
NAMES = {111: "Level unspecified", 112: "Basic", 113: "Secondary", 114: "Post-secondary"}
DISPLAY = {"majority": "Majority class", "keyword_rules": "Keyword rules (non-AI)",
           "tfidf_lr": "Model A: TF-IDF + logistic regression",
           "tfidf_nb": "Model B: TF-IDF + Naive Bayes", "embed_lr": "Model B: Embeddings + LR"}
N_BOOT = 1000
SEED = 0


def scores(y, p) -> dict:
    out = {"macro_f1": f1_score(y, p, average="macro", labels=LABELS),
           "accuracy": accuracy_score(y, p), "n": len(y)}
    per = f1_score(y, p, average=None, labels=LABELS, zero_division=0)
    out |= {f"f1_{NAMES[l]}": v for l, v in zip(LABELS, per)}
    return out


def bootstrap(y, preds: dict, ref: str = "keyword_rules") -> dict:
    rng = np.random.default_rng(SEED)
    n = len(y)
    draws = {m: [] for m in preds}
    for _ in range(N_BOOT):
        idx = rng.integers(0, n, n)
        for m, p in preds.items():
            draws[m].append(f1_score(y[idx], p[idx], average="macro", labels=LABELS))
    out = {}
    for m, d in draws.items():
        d = np.array(d)
        diff = d - np.array(draws[ref])
        diff_a = d - np.array(draws["tfidf_lr"])
        out[m] = {"macro_f1_ci": [float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))],
                  "diff_vs_rules": float(diff.mean()),
                  "diff_vs_rules_ci": [float(np.percentile(diff, 2.5)), float(np.percentile(diff, 97.5))],
                  "diff_vs_model_a": float(diff_a.mean()),
                  "diff_vs_model_a_ci": [float(np.percentile(diff_a, 2.5)), float(np.percentile(diff_a, 97.5))]}
    return out


def coverage_curve(y, proba, pred) -> pd.DataFrame:
    conf = proba.max(axis=1)
    rows = []
    for t in np.round(np.arange(0.25, 0.96, 0.05), 2):
        keep = conf >= t
        rows.append({"threshold": float(t), "share_auto_labelled": float(keep.mean()),
                     "accuracy_of_auto_labelled": float((pred[keep] == y[keep]).mean()) if keep.any() else None})
    return pd.DataFrame(rows)


def calibration_error(y, proba, classes, n_bins=10) -> float:
    """Expected calibration error: average gap between confidence and actual accuracy."""
    conf = proba.max(1)
    correct = classes[proba.argmax(1)] == y
    bins = np.minimum((conf * n_bins).astype(int), n_bins - 1)
    return float(sum(abs(conf[bins == b].mean() - correct[bins == b].mean()) * (bins == b).mean()
                     for b in range(n_bins) if (bins == b).any()))


def top_words(pipe, k=12) -> dict:
    word = pipe.named_steps["features"].transformer_list[0][1]
    n_word = len(word.vocabulary_)
    vocab = np.array(word.get_feature_names_out())
    coef = pipe.named_steps["clf"].coef_[:, :n_word]
    return {NAMES[l]: vocab[np.argsort(coef[i])[::-1][:k]].tolist()
            for i, l in enumerate(pipe.named_steps["clf"].classes_)}


def main() -> None:
    train = pd.read_csv(ROOT / "data" / "processed" / "train.csv.gz")
    test = pd.read_csv(ROOT / "data" / "processed" / "test.csv.gz")
    y = test["label"].to_numpy()

    preds, probas = {}, {}
    preds["majority"] = np.full(len(test), train["label"].mode()[0])
    preds["keyword_rules"] = np.array(rules.predict(test["text"]))

    tfidf = joblib.load(ROOT / "models" / "tfidf.joblib")
    probas["tfidf_lr"] = tfidf.predict_proba(test["text"])
    preds["tfidf_lr"] = tfidf.classes_[probas["tfidf_lr"].argmax(1)]

    nb_path = ROOT / "models" / "nb.joblib"
    if nb_path.exists():
        nb = joblib.load(nb_path)
        probas["tfidf_nb"] = nb.predict_proba(test["text"])
        preds["tfidf_nb"] = nb.classes_[probas["tfidf_nb"].argmax(1)]

    embed_path = ROOT / "models" / "embed.joblib"
    if embed_path.exists():
        clf = joblib.load(embed_path)
        E = models.embed_texts(test["text"], cache_name="test")
        probas["embed_lr"] = clf.predict_proba(E)
        preds["embed_lr"] = clf.classes_[probas["embed_lr"].argmax(1)]
    else:
        print("models/embed.joblib not found - skipping Model B")

    subsets = {"All 2024 test texts": np.ones(len(test), bool),
               "New projects only": test["new_project"].to_numpy(bool),
               "English": (test["language"] == "en").to_numpy(),
               "Not English": (test["language"] != "en").to_numpy()}
    rows = []
    for sname, mask in subsets.items():
        for m, p in preds.items():
            rows.append({"subset": sname, "model": m} | scores(y[mask], p[mask]))
    metrics = pd.DataFrame(rows)
    RES.mkdir(exist_ok=True)
    metrics.to_csv(RES / "test_metrics.csv", index=False)
    print(metrics[metrics.subset == "All 2024 test texts"].round(3).to_string(index=False))

    boot = bootstrap(y, preds)
    (RES / "bootstrap.json").write_text(json.dumps(boot, indent=2))

    conf = {}
    for m in preds:
        cm = confusion_matrix(y, preds[m], labels=LABELS)
        pd.DataFrame(cm, index=[NAMES[l] for l in LABELS],
                     columns=[NAMES[l] for l in LABELS]).to_csv(RES / f"confusion_{m}.csv")
        conf[m] = cm.tolist()

    cov = {}
    for m in probas:
        c = coverage_curve(y, probas[m], preds[m])
        c.to_csv(RES / f"coverage_{m}.csv", index=False)
        cov[m] = c.to_dict(orient="records")

    calib = {m: calibration_error(y, probas[m], np.array(LABELS)) for m in probas}
    (RES / "calibration.json").write_text(json.dumps(calib, indent=2))
    print("Expected calibration error:", {k: round(v, 3) for k, v in calib.items()})

    tw = top_words(tfidf)
    (RES / "top_words.json").write_text(json.dumps(tw, indent=2, ensure_ascii=False))

    out = test[["text", "label", "donor", "language", "new_project"]].copy()
    for m, p in preds.items():
        out[f"pred_{m}"] = p
    out["confidence_tfidf_lr"] = probas["tfidf_lr"].max(1).round(3)
    out.to_csv(RES / "test_predictions.csv", index=False)

    review_path = RES / "error_review.csv"
    already_reviewed = (review_path.exists() and
                        pd.read_csv(review_path)["my_judgement"].notna().any())
    errs = out[out["pred_tfidf_lr"] != out["label"]].sample(50, random_state=SEED).copy()
    errs["donor_label"] = errs["label"].map(NAMES)
    errs["model_label"] = errs["pred_tfidf_lr"].map(NAMES)
    errs["my_judgement"] = ""  # to fill in by hand: model_right / label_right / ambiguous
    if already_reviewed:
        print("results/error_review.csv already has judgements - not overwritten")
    else:
        errs[["text", "donor", "language", "donor_label", "model_label", "confidence_tfidf_lr",
              "my_judgement"]].to_csv(review_path, index=False)

    # Error analysis found after the test run: the U.S. changed how it codes Peace Corps
    # costs (Basic in 2019-2021, Level unspecified from 2022). Report it; models are unchanged.
    raw = pd.concat([pd.read_csv(f, low_memory=False, usecols=["Year", "ProjectTitle", "SectorCode"])
                     for f in sorted((ROOT / "data" / "raw").glob("crs_education_*.csv.gz"))])
    raw = raw[raw["ProjectTitle"].fillna("").str.contains("Peace Corps")]
    pc_codes = {int(y): {NAMES[int(k)]: int(v) for k, v in g["SectorCode"].value_counts().items()}
                for y, g in raw.groupby("Year")}
    pc = out["text"].str.contains("Peace Corps").to_numpy()
    err = (out["pred_tfidf_lr"] != out["label"]).to_numpy()
    keep = ~pc
    peace_corps = {
        "codes_by_year": pc_codes, "test_texts": int(pc.sum()),
        "model_a_errors": int((err & pc).sum()), "share_of_model_a_errors": float((err & pc).sum() / err.sum()),
        "macro_f1_without": {m: float(f1_score(y[keep], preds[m][keep], average="macro", labels=LABELS))
                             for m in ["keyword_rules", "tfidf_lr", "tfidf_nb"] if m in preds},
    }
    (RES / "peace_corps.json").write_text(json.dumps(peace_corps, indent=2))

    examples = (out[out["pred_tfidf_lr"] != out["label"]]
                .sort_values("confidence_tfidf_lr", ascending=False)
                .query("text.str.len() < 220", engine="python").head(6))
    summary = json.loads((RES / "data_summary.json").read_text())
    cv = pd.concat([pd.read_csv(f) for f in sorted(RES.glob("cv_*.csv"))], ignore_index=True)

    web = {
        "labels": [NAMES[l] for l in LABELS],
        "display": DISPLAY,
        "data_summary": summary,
        "cv": cv.fillna("").to_dict(orient="records"),
        "metrics": metrics.to_dict(orient="records"),
        "bootstrap": boot,
        "confusion": conf,
        "coverage": cov,
        "calibration": calib,
        "peace_corps": peace_corps,
        "top_words": tw,
        "confident_errors": [{"text": r.text, "donor_label": NAMES[r.label],
                              "model_label": NAMES[r.pred_tfidf_lr],
                              "confidence": float(r.confidence_tfidf_lr)} for r in examples.itertuples()],
    }
    review = RES / "error_review_summary.json"
    if review.exists():  # added by src/summarize_review.py after the manual check
        web["review"] = json.loads(review.read_text())
    (ROOT / "docs").mkdir(exist_ok=True)
    (ROOT / "docs" / "results.js").write_text(
        "// Generated by src/evaluate.py - do not edit by hand.\nwindow.RESULTS = " +
        json.dumps(web, indent=1, ensure_ascii=False, default=float) + ";\n")
    print("Wrote results/ and docs/results.js")


if __name__ == "__main__":
    main()
