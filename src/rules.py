"""Non-AI baseline: hand-written keyword rules (English, French, Spanish, German).

How it works: count keyword hits for each education level; pick the level with the
most hits (ties go to the more specific level: Post-secondary > Secondary > Basic).
If nothing matches, predict 111 "Level unspecified", which is also what a human
coder would fall back to when the level isn't stated.

The keyword lists were written from general knowledge of the sector and checked
against the TRAINING years only (2019-2023); the 2024 test set was not used.
"""
import re

from textutil import normalise

KEYWORDS = {
    114: [  # Post-secondary
        "university", "universities", "higher education", "tertiary", "postgraduate",
        "post graduate", "graduate students", "phd", "doctoral", "master s", "masters",
        "scholarship", "scholarships", "fellowship", "student mobility", "imputed student",
        "students from developing", "academic exchange", "college",
        "universite", "enseignement superieur", "bourse", "bourses", "etudiants", "doctorat",
        "universidad", "educacion superior", "beca", "becas", "estudiantes universitarios",
        "hochschul", "studierende", "stipendi", "universitat",
    ],
    113: [  # Secondary incl. vocational
        "secondary school", "secondary schools", "secondary education", "upper secondary", "high school", "high schools",
        "vocational", "tvet", "technical and vocational", "apprentice", "apprenticeship",
        "skills training", "skills development", "job training", "employability",
        "professional training", "technical training",
        "formation professionnelle", "secondaire", "lycee", "enseignement technique",
        "insertion professionnelle",
        "secundaria", "formacion profesional", "capacitacion laboral", "formacion tecnica",
        "berufsbildung", "berufliche bildung", "ausbildung",
    ],
    112: [  # Basic
        "primary school", "primary schools", "primary education", "basic education", "early childhood",
        "pre primary", "preprimary", "pre school", "preschool", "kindergarten", "nursery",
        "literacy", "numeracy", "school feeding", "school meals", "foundational learning",
        "out of school", "lower secondary", "elementary", "life skills", "children s education",
        "ecole primaire", "ecoles primaires", "enseignement primaire", "education de base", "alphabetisation",
        "prescolaire", "maternelle", "cantine scolaire", "enseignement fondamental",
        "escuela primaria", "escuelas primarias", "educacion primaria", "educacion basica", "alfabetizacion",
        "preescolar", "educacion inicial", "primera infancia",
        "grundbildung", "grundschule", "alphabetisierung",
    ],
}
PRIORITY = [114, 113, 112]
DEFAULT = 111

# "post secondary" must not count as a Secondary hit
_POST_SECONDARY = re.compile(r"\bpost secondary\b")
_PATTERNS = {lab: [re.compile(r"\b" + re.escape(k) + r"\b") for k in kws]
             for lab, kws in KEYWORDS.items()}


def predict_one(text: str) -> int:
    s = normalise(text)
    post_sec = len(_POST_SECONDARY.findall(s))
    s_wo = _POST_SECONDARY.sub(" ", s)
    scores = {lab: sum(len(p.findall(s_wo)) for p in pats) for lab, pats in _PATTERNS.items()}
    scores[114] += post_sec
    best = max(scores.values())
    if best == 0:
        return DEFAULT
    for lab in PRIORITY:
        if scores[lab] == best:
            return lab
    return DEFAULT


def predict(texts) -> list:
    return [predict_one(t) for t in texts]
