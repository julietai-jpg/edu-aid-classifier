"""Summarise the manual review of 50 random test errors.

1. Open results/error_review.csv and, for each row, write one of these in the
   `my_judgement` column:
      model_right   the description supports the model; the donor's code looks wrong
      label_right   the donor's code is right; the model made a mistake
      ambiguous     the text doesn't say which level, or both are defensible
2. Run:  python src/summarize_review.py
   This writes results/error_review_summary.json and adds the counts to the webpage.
"""
import json
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
VALID = {"model_right", "label_right", "ambiguous"}


def main() -> None:
    df = pd.read_csv(ROOT / "results" / "error_review.csv")
    j = df["my_judgement"].fillna("").astype(str).str.strip().str.lower()
    bad = sorted(set(j[(j != "") & ~j.isin(VALID)]))
    if bad:
        raise SystemExit(f"Unknown judgements {bad}; use one of {sorted(VALID)}")
    done = j[j != ""]
    if len(done) < len(df):
        raise SystemExit(f"{len(df) - len(done)} rows still have no judgement.")
    summary = {"n": int(len(done)), "counts": done.value_counts().to_dict()}
    (ROOT / "results" / "error_review_summary.json").write_text(json.dumps(summary, indent=2))

    js_path = ROOT / "docs" / "results.js"
    js = js_path.read_text()
    head, body = js.split("window.RESULTS = ", 1)
    data = json.loads(body.rstrip().rstrip(";"))
    data["review"] = summary
    js_path.write_text(head + "window.RESULTS = " + json.dumps(data, indent=1, ensure_ascii=False) + ";\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
