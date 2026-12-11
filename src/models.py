"""Model definitions.

Model A: TF-IDF (word 1-2 grams + character 3-5 grams) -> logistic regression.
Model B: multilingual sentence embeddings (paraphrase-multilingual-MiniLM-L12-v2)
         -> logistic regression.
Fallback Model B (no download needed): word TF-IDF -> Complement Naive Bayes.
The logistic regressions use class_weight="balanced" because the classes are uneven.
"""
from pathlib import Path

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import ComplementNB
from sklearn.pipeline import FeatureUnion, Pipeline

ROOT = Path(__file__).resolve().parents[1]
EMBED_MODEL = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
EMBED_CACHE = ROOT / "data" / "processed" / "embeddings"


def tfidf_lr(C: float = 2.0, use_char: bool = True) -> Pipeline:
    feats = [("word", TfidfVectorizer(ngram_range=(1, 2), min_df=2, max_features=200_000,
                                      sublinear_tf=True, strip_accents="unicode"))]
    if use_char:
        feats.append(("char", TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), min_df=3,
                                              max_features=200_000, sublinear_tf=True)))
    return Pipeline([
        ("features", FeatureUnion(feats)),
        ("clf", LogisticRegression(C=C, class_weight="balanced", solver="saga", tol=1e-3, max_iter=1000, random_state=42)),
    ])


def tfidf_nb(alpha: float = 0.3) -> Pipeline:
    return Pipeline([
        ("features", TfidfVectorizer(ngram_range=(1, 2), min_df=2, max_features=200_000,
                                     sublinear_tf=True, strip_accents="unicode")),
        ("clf", ComplementNB(alpha=alpha)),
    ])


def embed_lr(C: float = 1.0) -> LogisticRegression:
    return LogisticRegression(C=C, class_weight="balanced", max_iter=3000, random_state=42)


def embed_texts(texts, cache_name: str | None = None) -> np.ndarray:
    """Encode texts with the multilingual model; cache to disk because it is slow on CPU."""
    if cache_name:
        path = EMBED_CACHE / f"{cache_name}.npy"
        if path.exists():
            arr = np.load(path)
            if len(arr) == len(texts):
                return arr
    from sentence_transformers import SentenceTransformer
    model = SentenceTransformer(EMBED_MODEL, device="cpu")
    arr = model.encode(list(texts), batch_size=64, show_progress_bar=False,
                       normalize_embeddings=True)
    if cache_name:
        EMBED_CACHE.mkdir(parents=True, exist_ok=True)
        np.save(path, arr)
    return arr
