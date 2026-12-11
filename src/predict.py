"""Classify new aid project descriptions with the trained model (Model A by default).

Each result has a status:
  ok                  confident prediction
  needs_review        model confidence below the threshold -> a person should check
  insufficient_text   empty / non-text / fewer than 3 words -> no prediction is made

Usage:
  python src/predict.py "Construction of primary schools in rural Niger"
  python src/predict.py --csv my_projects.csv --column description --out labelled.csv
"""
import argparse
import sys
from pathlib import Path

import joblib
import pandas as pd

from textutil import detect_language, normalise

ROOT = Path(__file__).resolve().parents[1]
NAMES = {111: "Level unspecified", 112: "Basic", 113: "Secondary", 114: "Post-secondary"}
MIN_WORDS = 3
MAX_CHARS = 5000
DEFAULT_THRESHOLD = 0.6

_model_cache = {}


def load_model(path: Path = ROOT / "models" / "tfidf.joblib"):
    if path not in _model_cache:
        if not path.exists():
            raise FileNotFoundError(
                f"No trained model at {path}. Run `python src/train.py --model tfidf` first.")
        _model_cache[path] = joblib.load(path)
    return _model_cache[path]


def classify(texts, threshold: float = DEFAULT_THRESHOLD, model=None) -> list[dict]:
    if isinstance(texts, str):
        texts = [texts]
    if not 0 <= threshold <= 1:
        raise ValueError("threshold must be between 0 and 1")
    model = model if model is not None else load_model()

    results, to_score = [], []
    for i, raw in enumerate(texts):
        warnings = []
        if raw is None or (isinstance(raw, float) and pd.isna(raw)):
            text = ""
        elif not isinstance(raw, str):
            text = str(raw)
            warnings.append(f"input was {type(raw).__name__}, converted to text")
        else:
            text = raw.strip()
        if len(text) > MAX_CHARS:
            text = text[:MAX_CHARS]
            warnings.append(f"text truncated to {MAX_CHARS} characters")

        res = {"input_index": i, "label": None, "label_name": None, "confidence": None,
               "status": None, "language": None, "warnings": warnings}
        if len(normalise(text).split()) < MIN_WORDS:
            res["status"] = "insufficient_text"
            res["warnings"].append(f"needs at least {MIN_WORDS} words")
        else:
            res["language"] = detect_language(text)
            if res["language"] not in {"en", "fr", "es"}:
                res["warnings"].append(
                    f"detected language '{res['language']}' is rare in the training data")
            to_score.append((i, text))
        results.append(res)

    if to_score:
        idx, batch = zip(*to_score)
        proba = model.predict_proba(list(batch))
        for j, i in enumerate(idx):
            k = proba[j].argmax()
            lab = int(model.classes_[k])
            conf = float(proba[j][k])
            results[i].update(label=lab, label_name=NAMES[lab], confidence=round(conf, 3),
                              status="ok" if conf >= threshold else "needs_review")
    return results


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("text", nargs="*", help="one or more descriptions")
    ap.add_argument("--csv", help="CSV file with descriptions")
    ap.add_argument("--column", default="text", help="column holding the descriptions")
    ap.add_argument("--out", help="where to save results (CSV); default prints them")
    ap.add_argument("--threshold", type=float, default=DEFAULT_THRESHOLD)
    args = ap.parse_args()

    try:
        if args.csv:
            path = Path(args.csv)
            if not path.exists():
                sys.exit(f"Error: file not found: {path}")
            df = pd.read_csv(path)
            if args.column not in df.columns:
                sys.exit(f"Error: column '{args.column}' not in {list(df.columns)}")
            texts = df[args.column].tolist()
        elif args.text:
            texts = [" ".join(args.text)]
        else:
            sys.exit("Error: give a description or --csv FILE")
        out = pd.DataFrame(classify(texts, threshold=args.threshold))
    except (FileNotFoundError, ValueError) as e:
        sys.exit(f"Error: {e}")

    out["warnings"] = out["warnings"].map("; ".join)
    if args.out:
        out.to_csv(args.out, index=False)
        print(f"Saved {len(out)} results to {args.out}")
    else:
        print(out.drop(columns="input_index").to_string(index=False))


if __name__ == "__main__":
    main()
