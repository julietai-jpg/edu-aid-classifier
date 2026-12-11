# Which level of education does this aid project fund?

Classifying OECD aid project descriptions into four education levels with machine learning,
compared with a keyword-rule (non-AI) baseline.

**Webpage:** https://julietai-jpg.github.io/edu-aid-classifier-/ &nbsp;·&nbsp; MIT 15.561 HW 4, Julie (Zhuoyan) Tai

| Method (2024 held-out test set) | Macro-F1 | Macro-F1, new projects |
|---|---|---|
| Majority class | 0.115 | 0.127 |
| Keyword rules (non-AI) | 0.529 | 0.505 |
| **Model A: TF-IDF + logistic regression** | **0.691** | **0.652** |
| Model B: TF-IDF + Naive Bayes | 0.691 | 0.671 |

## The task

- **Input:** an aid project's title and description (CRS `ProjectTitle`, `ShortDescription`, `LongDescription`).
- **Output:** one of four DAC education sectors — 111 Level unspecified, 112 Basic, 113 Secondary, 114 Post-secondary —
  with a confidence score and a status (`ok`, `needs_review`, `insufficient_text`).
- **Labels:** the sector codes donors reported to the OECD.

## Data

OECD Creditor Reporting System (CRS), project-level flows, 2019–2024
([OECD Data Explorer](https://data-explorer.oecd.org/), dataset "CRS: Creditor Reporting System (flows)"),
downloaded with [`oda_reader`](https://docs.one.org/tools/oda-reader/). Only education rows (sector codes 111–114) are kept.

| File | What it is |
|---|---|
| `data/raw/crs_education_<year>.csv.gz` | education rows from each year's official CRS file (210,725 rows in total) |
| `data/processed/train.csv.gz` | 52,629 unique descriptions, 2019–2023 (used for training and cross-validation) |
| `data/processed/test.csv.gz` | 11,199 unique 2024 descriptions not seen in 2019–2023 (**evaluation data**, used once) |

The raw files are included so the results can be reproduced even if the OECD revises its data later.

## Reproduce the numbers and figures

Python 3.11+.

```bash
pip install -r requirements.txt

# 1. Data (optional: data/raw/ is already in the repo). Needs internet access to *.oecd.org.
python src/download_data.py --years 2019 2020 2021 2022 2023 2024
#    If a year fails because of a Cloudflare check, wait a minute and re-run; finished years are skipped.

# 2. Clean, de-duplicate and split            (~2 min)  -> data/processed/, results/data_summary.json
python src/prepare.py

# 3. Cross-validate and fit                    (~20 min on a laptop, mostly Model A's grid)
python src/train.py --model baselines        # majority class + keyword rules
python src/train.py --model tfidf            # Model A  -> models/tfidf.joblib
python src/train.py --model nb               # Model B  -> models/nb.joblib

# 4. Evaluate once on the 2024 test set        (~1 min)  -> results/, docs/results.js
python src/evaluate.py

# 5. Tests
pytest -q
```

Every number and chart on the webpage is read from `docs/results.js`, which `src/evaluate.py` writes.
Open `docs/index.html` in a browser to view the page locally.

### Optional: manual error review

`results/error_review.csv` holds 50 random Model A errors. Fill in `my_judgement` for each row
(`model_right`, `label_right` or `ambiguous`) and run `python src/summarize_review.py`. The counts then
appear on the webpage. Re-running `evaluate.py` will not overwrite a reviewed file.

### Optional: embedding model

`python src/train.py --model embed` trains a multilingual sentence-embedding model + logistic regression
(`sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2`). It needs `pip install sentence-transformers`
and internet access to Hugging Face. It was the original plan for Model B, but it isn't part of the reported results.

## Use the trained model

```bash
python src/predict.py "Scholarships for master's students at French universities"
python src/predict.py --csv my_projects.csv --column description --out labelled.csv --threshold 0.6
```

Empty, missing or very short inputs return `insufficient_text`, and low-confidence predictions return `needs_review`.
Very long inputs are truncated with a warning. Missing files, missing columns and bad thresholds give clear error messages.

## Repository layout

```
src/
  download_data.py     fetch CRS files, keep education rows
  prepare.py           build texts, de-duplicate, label, time split
  textutil.py          text cleaning + language detection
  rules.py             keyword-rule baseline (non-AI)
  models.py            Model A, Model B, (optional) embedding model
  train.py             grouped 5-fold CV on 2019–2023, fit final models
  evaluate.py          one-time evaluation on 2024, writes results/ and docs/results.js
  predict.py           classify new descriptions, with input checks
  summarize_review.py  tally the manual error review
tests/test_pipeline.py 23 tests (cleaning, rules, input handling)
data/  models/  results/
docs/index.html        the webpage (served by GitHub Pages)
```

## Publish the webpage (GitHub Pages)

1. Push this repository to a **public** GitHub repo.
2. In `docs/index.html`, set `REPO_URL` (one line near the bottom) to the repo's address, and update the webpage link at the top of this README.
3. On GitHub, go to Settings → Pages → Build and deployment: "Deploy from a branch", branch `main`, folder `/docs`.
4. After a minute the page is live at `https://<username>.github.io/<repo>/`. Check it in a private/incognito window.

No API keys are used anywhere in this project.
