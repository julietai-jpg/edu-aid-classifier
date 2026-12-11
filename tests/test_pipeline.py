"""Tests for text cleaning, the keyword baseline and input handling in predict.py.

Run:  pytest -q
The predict tests use a tiny model trained in the test itself, so they run without
the real data or a trained model on disk.
"""
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import predict  # noqa: E402
import rules  # noqa: E402
from models import tfidf_lr  # noqa: E402
from textutil import build_text, normalise  # noqa: E402


# ---------- text cleaning ----------
def test_build_text_skips_repeated_fields():
    assert build_text("School meals", "SCHOOL MEALS", "School meals in Mali") == "School meals in Mali"


def test_build_text_handles_missing_values():
    assert build_text(None, float("nan"), "Teacher training") == "Teacher training"
    assert build_text(None, None, None) == ""


def test_normalise_strips_accents_numbers_punctuation():
    assert normalise("Éducation  primaire, 2024!") == "education primaire"


# ---------- keyword baseline ----------
@pytest.mark.parametrize("text,expected", [
    ("Scholarships for university students", 114),
    ("Bourses d'études pour l'enseignement supérieur", 114),
    ("Technical and vocational education and training (TVET) centre", 113),
    ("Construction of primary schools", 112),
    ("Alfabetización de adultos", 112),
    ("Support to the education ministry", 111),        # no level mentioned
    ("Post-secondary education reform", 114),          # 'secondary' inside 'post-secondary'
])
def test_rules(text, expected):
    assert rules.predict_one(text) == expected


# ---------- predict.py input handling ----------
@pytest.fixture(scope="module")
def tiny_model():
    texts = ["primary school construction", "early childhood education centres",
             "university scholarships abroad", "higher education research grants",
             "vocational training for youth", "secondary school teachers",
             "education ministry policy support", "education sector management"] * 5
    y = np.array([112, 112, 114, 114, 113, 113, 111, 111] * 5)
    return tfidf_lr(C=10, use_char=False).fit(texts, y)


def test_predict_normal_text(tiny_model):
    r = predict.classify("New primary school construction in rural areas", model=tiny_model)[0]
    assert r["label"] == 112 and r["status"] in {"ok", "needs_review"}
    assert 0 <= r["confidence"] <= 1


@pytest.mark.parametrize("bad", ["", "   ", None, float("nan"), "ok", "123 456"])
def test_predict_rejects_empty_or_short(tiny_model, bad):
    r = predict.classify([bad], model=tiny_model)[0]
    assert r["status"] == "insufficient_text" and r["label"] is None


def test_predict_converts_non_string(tiny_model):
    r = predict.classify([12345], model=tiny_model)[0]
    assert r["status"] == "insufficient_text"
    assert any("converted" in w for w in r["warnings"])


def test_predict_truncates_very_long_text(tiny_model):
    r = predict.classify(["university scholarships " * 2000], model=tiny_model)[0]
    assert any("truncated" in w for w in r["warnings"]) and r["label"] == 114


def test_predict_low_confidence_goes_to_review(tiny_model):
    r = predict.classify(["education support programme"], threshold=0.99, model=tiny_model)[0]
    assert r["status"] == "needs_review"


def test_predict_bad_threshold(tiny_model):
    with pytest.raises(ValueError):
        predict.classify(["primary school construction"], threshold=1.5, model=tiny_model)


def test_predict_mixed_batch_keeps_order(tiny_model):
    out = predict.classify(["university scholarships abroad", "", "primary school construction"],
                           model=tiny_model)
    assert [r["status"] == "insufficient_text" for r in out] == [False, True, False]
    assert out[0]["label"] == 114 and out[2]["label"] == 112


def test_missing_model_file_gives_clear_error(tmp_path):
    with pytest.raises(FileNotFoundError, match="train.py"):
        predict.load_model(tmp_path / "nope.joblib")
