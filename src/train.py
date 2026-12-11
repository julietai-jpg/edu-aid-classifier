"""Choose model settings with grouped cross-validation on the TRAINING years only,
then fit the chosen settings on all training data and save the model.

Folds are grouped by donor + project title, so near-identical descriptions of the
same project (e.g. repeated in different years) never sit on both sides of a fold.

Usage:
    python src/train.py --model tfidf
    python src/train.py --model embed
    python src/train.py --model nb            # fallback Model B if the embedding model can't be downloaded
    python src/train.py --model baselines     # CV scores for majority class + keyword rules
Output: models/<model>.joblib, results/cv_<model>.csv
"""
import argparse
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import f1_score
from sklearn.model_selection import GroupKFold

import models
import rules

ROOT = Path(__file__).resolve().parents[1]
N_FOLDS = 5
SEED = 42


def folds(train: pd.DataFrame):
    gkf = GroupKFold(n_splits=N_FOLDS, shuffle=True, random_state=SEED)
    return list(gkf.split(train, train["label"], groups=train["title_key"]))


def cv_scores(fit_predict, train, splits) -> list:
    out = []
    for tr_idx, va_idx in splits:
        pred = fit_predict(tr_idx, va_idx)
        out.append(f1_score(train["label"].iloc[va_idx], pred, average="macro"))
    return out


def run_baselines(train, splits):
    y = train["label"].to_numpy()
    rows = []
    maj = lambda tr, va: np.full(len(va), pd.Series(y[tr]).mode()[0])
    rows.append({"model": "majority", "setting": "-", "scores": cv_scores(maj, train, splits)})
    rule_pred = np.array(rules.predict(train["text"]))
    rows.append({"model": "keyword_rules", "setting": "-",
                 "scores": cv_scores(lambda tr, va: rule_pred[va], train, splits)})
    return rows, None


def run_tfidf(train, splits):
    X, y = train["text"].to_numpy(), train["label"].to_numpy()
    rows = []
    for use_char in (False, True):
        for C in (1.0, 4.0, 16.0):
            t = time.time()
            def fp(tr, va):
                m = models.tfidf_lr(C=C, use_char=use_char).fit(X[tr], y[tr])
                return m.predict(X[va])
            s = cv_scores(fp, train, splits)
            setting = f"C={C}, char_ngrams={use_char}"
            print(f"{setting}: macro-F1 {np.mean(s):.3f} ({time.time()-t:.0f}s)", flush=True)
            rows.append({"model": "tfidf_lr", "setting": setting, "C": C, "use_char": use_char, "scores": s})
    # Prefer the simpler word-only model unless character n-grams help by more than 0.005
    best_all = max(rows, key=lambda r: np.mean(r["scores"]))
    best_word = max((r for r in rows if not r["use_char"]), key=lambda r: np.mean(r["scores"]))
    best = best_word if np.mean(best_all["scores"]) - np.mean(best_word["scores"]) <= 0.005 else best_all
    print(f"Chosen: {best['setting']}")
    final = models.tfidf_lr(C=best["C"], use_char=best["use_char"]).fit(X, y)
    return rows, final


def run_nb(train, splits):
    X, y = train["text"].to_numpy(), train["label"].to_numpy()
    rows = []
    for a in (0.1, 0.3, 1.0):
        def fp(tr, va):
            return models.tfidf_nb(alpha=a).fit(X[tr], y[tr]).predict(X[va])
        s = cv_scores(fp, train, splits)
        print(f"alpha={a}: macro-F1 {np.mean(s):.3f}", flush=True)
        rows.append({"model": "tfidf_nb", "setting": f"alpha={a}", "alpha": a, "scores": s})
    best = max(rows, key=lambda r: np.mean(r["scores"]))
    final = models.tfidf_nb(alpha=best["alpha"]).fit(X, y)
    return rows, final


def run_embed(train, splits):
    E = models.embed_texts(train["text"], cache_name="train")
    y = train["label"].to_numpy()
    rows = []
    for C in (0.3, 1.0, 3.0, 10.0):
        def fp(tr, va):
            return models.embed_lr(C=C).fit(E[tr], y[tr]).predict(E[va])
        s = cv_scores(fp, train, splits)
        print(f"C={C}: macro-F1 {np.mean(s):.3f}", flush=True)
        rows.append({"model": "embed_lr", "setting": f"C={C}", "C": C, "scores": s})
    best = max(rows, key=lambda r: np.mean(r["scores"]))
    final = models.embed_lr(C=best["C"]).fit(E, y)
    return rows, final


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", choices=["baselines", "tfidf", "embed", "nb"], required=True)
    args = ap.parse_args()

    train = pd.read_csv(ROOT / "data" / "processed" / "train.csv.gz")
    splits = folds(train)
    runner = {"baselines": run_baselines, "tfidf": run_tfidf, "embed": run_embed, "nb": run_nb}[args.model]
    rows, final = runner(train, splits)

    res = pd.DataFrame([{k: v for k, v in r.items() if k != "scores"} |
                        {"cv_macro_f1_mean": np.mean(r["scores"]), "cv_macro_f1_sd": np.std(r["scores"])}
                        for r in rows])
    (ROOT / "results").mkdir(exist_ok=True)
    res.to_csv(ROOT / "results" / f"cv_{args.model}.csv", index=False)
    print(res.round(3).to_string(index=False))

    if final is not None:
        (ROOT / "models").mkdir(exist_ok=True)
        joblib.dump(final, ROOT / "models" / f"{args.model}.joblib", compress=3)
        print(f"Saved models/{args.model}.joblib")


if __name__ == "__main__":
    main()
