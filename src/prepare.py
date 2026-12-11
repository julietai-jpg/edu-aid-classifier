"""Clean CRS education rows into a deduplicated text-classification dataset.

Steps
1. Build one text per row from ProjectTitle + ShortDescription + LongDescription
   (fields that repeat each other, e.g. a title copied in capitals, are kept once).
2. Label = 3-digit DAC education sector code:
     111 Education, level unspecified | 112 Basic | 113 Secondary | 114 Post-secondary
3. Collapse repeated descriptions. The CRS repeats the same text across years and
   disbursement rows; keeping duplicates would let the model memorise test items.
   Each unique (normalised) text gets its majority label; exact ties are dropped.
4. Time split: train = 2019-2023, test = 2024 (held out, never used for tuning).
   Test texts that also appear in the training years are removed from the test set.
5. Flag "new project" test items: the donor + title combination never appears in
   training. This is the harder, more realistic subset.

Usage:  python src/prepare.py
Output: data/processed/train.csv.gz, data/processed/test.csv.gz, results/data_summary.json
"""
import glob
import json
import re
from pathlib import Path

import pandas as pd

from textutil import build_text, normalise, detect_language

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
PROC = ROOT / "data" / "processed"
RESULTS = ROOT / "results"

LABELS = {111: "Level unspecified", 112: "Basic", 113: "Secondary", 114: "Post-secondary"}
TEST_YEAR = 2024
MIN_WORDS = 3


def collapse(df: pd.DataFrame) -> pd.DataFrame:
    """One row per unique normalised text, with its majority label."""
    counts = df.groupby(["norm", "label"]).size().rename("n").reset_index()
    counts = counts.sort_values(["norm", "n"], ascending=[True, False])
    top = counts.groupby("norm").head(2).copy()
    top["rank"] = top.groupby("norm").cumcount()
    first = top[top["rank"] == 0].set_index("norm")
    second = top[top["rank"] == 1].set_index("norm")["n"]
    first["tie"] = second.reindex(first.index).eq(first["n"])
    first["n_labels"] = df.groupby("norm")["label"].nunique()
    keep = first[~first["tie"]].reset_index()[["norm", "label", "n_labels"]]

    meta = (df.sort_values("Year")
              .groupby("norm")
              .agg(text=("text", "first"), year=("Year", "min"), donor=("DonorName", "first"),
                   title_key=("title_key", "first"), n_rows=("text", "size")))
    out = keep.merge(meta, left_on="norm", right_index=True)
    return out, int(first["tie"].sum())


def main() -> None:
    files = sorted(glob.glob(str(RAW / "crs_education_*.csv.gz")))
    if not files:
        raise SystemExit("No raw files found. Run src/download_data.py first.")
    df = pd.concat([pd.read_csv(f, low_memory=False) for f in files], ignore_index=True)
    n_raw = len(df)

    df["label"] = pd.to_numeric(df["SectorCode"], errors="coerce")
    bad = ~df["label"].isin(LABELS)
    if bad.any():
        print(f"Skipping {bad.sum()} rows with unexpected sector codes")
    df = df[~bad].copy()
    df["label"] = df["label"].astype(int)

    df["text"] = [build_text(t, s, l) for t, s, l in
                  zip(df["ProjectTitle"], df["ShortDescription"], df["LongDescription"])]
    df["norm"] = df["text"].map(normalise)
    df = df[df["norm"].str.split().str.len() >= MIN_WORDS].copy()
    df["title_key"] = (df["DonorName"].fillna("").str.lower() + "||" +
                       df["ProjectTitle"].fillna("").map(normalise))

    train_rows = df[df["Year"] < TEST_YEAR]
    test_rows = df[df["Year"] == TEST_YEAR]
    train, ties_tr = collapse(train_rows)
    test, ties_te = collapse(test_rows)

    seen_text = set(train["norm"])
    n_test_before = len(test)
    test = test[~test["norm"].isin(seen_text)].copy()
    test["new_project"] = ~test["title_key"].isin(set(train["title_key"]))

    for d in (train, test):
        d["language"] = d["text"].map(detect_language)
        d["label_name"] = d["label"].map(LABELS)

    cols = ["text", "label", "label_name", "year", "donor", "language", "n_rows", "n_labels", "title_key"]
    PROC.mkdir(parents=True, exist_ok=True)
    RESULTS.mkdir(parents=True, exist_ok=True)
    train[cols].to_csv(PROC / "train.csv.gz", index=False)
    test[cols + ["new_project"]].to_csv(PROC / "test.csv.gz", index=False)

    summary = {
        "raw_rows": n_raw,
        "years": sorted(int(y) for y in df["Year"].unique()),
        "train_unique_texts": len(train),
        "test_unique_texts_before_overlap_removal": n_test_before,
        "test_unique_texts": len(test),
        "test_new_project_texts": int(test["new_project"].sum()),
        "texts_dropped_for_label_ties": ties_tr + ties_te,
        "train_texts_with_conflicting_labels": int((train["n_labels"] > 1).sum()),
        "train_label_counts": train["label_name"].value_counts().to_dict(),
        "test_label_counts": test["label_name"].value_counts().to_dict(),
        "train_language_share": train["language"].value_counts(normalize=True).round(3).head(6).to_dict(),
        "test_language_share": test["language"].value_counts(normalize=True).round(3).head(6).to_dict(),
    }
    (RESULTS / "data_summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
