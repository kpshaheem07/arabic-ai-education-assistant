"""Simple Arabic answer comparison using TF-IDF and cosine similarity."""

import re

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


DIACRITICS = re.compile(r"[\u0610-\u061A\u064B-\u065F\u0670\u06D6-\u06ED]")
TATWEEL = "\u0640"
NORMALIZE_MAP = str.maketrans(
    {
        "أ": "ا",
        "إ": "ا",
        "آ": "ا",
        "ٱ": "ا",
        "ى": "ي",
        "ؤ": "و",
        "ئ": "ي",
    }
)


def normalize_arabic(text):
    """Make common Arabic spelling variants more comparable."""
    text = DIACRITICS.sub("", text)
    text = text.replace(TATWEEL, "")
    text = text.translate(NORMALIZE_MAP)
    text = re.sub(r"[^\w\s]", " ", text, flags=re.UNICODE)
    text = text.replace("_", " ")
    return " ".join(text.split())


def evaluate_answer(reference_answer, student_answer, max_score=10):
    """Return a similarity-based score. This is not a full correctness judge."""
    reference = normalize_arabic(reference_answer or "")
    student = normalize_arabic(student_answer or "")

    if not reference:
        raise ValueError("Please enter the teacher's reference answer.")
    if not student:
        raise ValueError("Please enter the student's answer.")

    vectorizer = TfidfVectorizer(
        lowercase=False,
        token_pattern=r"(?u)\b\w+\b",
    )
    vectors = vectorizer.fit_transform([reference, student])
    similarity = float(cosine_similarity(vectors[0:1], vectors[1:2])[0][0])

    score = round(similarity * max_score, 2)
    percent = round(similarity * 100, 1)
    reference_words = set(reference.split())
    student_words = set(student.split())
    shared_words = sorted(reference_words & student_words)

    return {
        "similarity": round(similarity, 4),
        "percent": percent,
        "score": score,
        "max_score": max_score,
        "shared_words": shared_words,
    }
