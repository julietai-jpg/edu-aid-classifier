"""Text helpers shared by data preparation, models and prediction."""
import re
import unicodedata

from langdetect import DetectorFactory, LangDetectException, detect

DetectorFactory.seed = 0  # make language detection deterministic


def _clean(x) -> str:
    if x is None:
        return ""
    if isinstance(x, float):  # pandas NaN
        return ""
    s = str(x).strip()
    return "" if s.lower() in {"nan", "none", "null"} else s


def build_text(title, short, long) -> str:
    """Join the three CRS text fields, skipping any field already contained in another."""
    parts = []
    for p in (_clean(title), _clean(short), _clean(long)):
        if not p:
            continue
        low = p.lower()
        if any(low in q.lower() for q in parts):
            continue
        parts = [q for q in parts if q.lower() not in low]  # drop earlier fields this one contains
        parts.append(p)
    return " | ".join(parts)


def normalise(text: str) -> str:
    """Lower-case, strip accents, numbers and punctuation; used for de-duplication."""
    s = unicodedata.normalize("NFKD", _clean(text)).encode("ascii", "ignore").decode()
    s = re.sub(r"\d+", " ", s.lower())
    s = re.sub(r"[^a-z]+", " ", s)
    return re.sub(r"\s+", " ", s).strip()


def detect_language(text: str) -> str:
    try:
        return detect(_clean(text)[:500]) if _clean(text) else "unknown"
    except LangDetectException:
        return "unknown"
