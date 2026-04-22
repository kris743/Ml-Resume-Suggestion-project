"""
model.py
────────
Machine-learning utilities for the Resume Matcher app.
• Generates synthetic training data for a "fit / not-fit" classifier.
• Trains a Logistic Regression model on TF-IDF features.
• Provides helpers to score a resume against a job description.
"""

from __future__ import annotations

import random
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import cross_val_score

from preprocessing import clean_text

# ════════════════════════════════════════════════════════════════════════════
# 1.  SYNTHETIC TRAINING DATA
# ════════════════════════════════════════════════════════════════════════════

_SKILL_POOLS: dict[str, list[str]] = {
    "python_dev": [
        "python", "django", "flask", "fastapi", "pandas", "numpy",
        "scikit-learn", "pytorch", "tensorflow", "sql", "docker",
        "rest api", "git", "linux", "aws", "machine learning",
        "data analysis", "deep learning", "nlp", "computer vision",
    ],
    "web_dev": [
        "javascript", "typescript", "react", "angular", "vue",
        "node.js", "express", "html", "css", "tailwind", "graphql",
        "mongodb", "postgresql", "firebase", "webpack", "next.js",
        "responsive design", "figma", "ui ux", "sass",
    ],
    "data_engineer": [
        "sql", "python", "spark", "hadoop", "airflow", "kafka",
        "etl", "snowflake", "redshift", "bigquery", "dbt",
        "data warehouse", "data pipeline", "aws", "gcp", "azure",
        "terraform", "docker", "kubernetes", "ci cd",
    ],
    "devops": [
        "docker", "kubernetes", "terraform", "ansible", "jenkins",
        "ci cd", "aws", "gcp", "azure", "linux", "bash",
        "monitoring", "prometheus", "grafana", "helm", "git",
        "infrastructure as code", "networking", "security", "python",
    ],
    "data_science": [
        "python", "r", "sql", "machine learning", "deep learning",
        "statistics", "pandas", "numpy", "scikit-learn", "tensorflow",
        "pytorch", "nlp", "computer vision", "data visualization",
        "tableau", "power bi", "hypothesis testing", "a b testing",
        "feature engineering", "model deployment",
    ],
}

_JD_TEMPLATES = [
    "We are looking for a {role} with expertise in {skills}. "
    "The ideal candidate should have {n}+ years of experience.",
    "Join our team as a {role}. You will work with {skills}. "
    "Strong problem-solving skills are required.",
    "Seeking an experienced {role} proficient in {skills}. "
    "You will design, develop, and maintain systems.",
    "{role} needed. Key skills: {skills}. "
    "Collaborate with cross-functional teams to deliver solutions.",
]

_RESUME_TEMPLATES = [
    "Experienced {role} skilled in {skills}. "
    "Worked on multiple projects involving {extra}.",
    "{role} with {n} years of experience. Technologies: {skills}. "
    "Passionate about building scalable solutions.",
    "Proficient {role}. Core competencies include {skills}. "
    "Delivered production-grade applications using {extra}.",
    "Detail-oriented {role} with hands-on experience in {skills}. "
    "Contributed to open-source projects in {extra}.",
]


def _pick(pool: list[str], k: int) -> list[str]:
    return random.sample(pool, min(k, len(pool)))


def generate_training_data(n_samples: int = 600, seed: int = 42) -> tuple[list[str], list[int]]:
    """
    Generate labelled (text_pair, label) training data.
    • label=1  → resume matches the JD  (same domain, high skill overlap)
    • label=0  → resume does NOT match   (different domain)
    Returns (combined_texts, labels)  where each combined_text is the
    concatenation of a JD and a resume after cleaning.
    """
    random.seed(seed)
    domains = list(_SKILL_POOLS.keys())
    texts, labels = [], []

    for _ in range(n_samples):
        jd_domain = random.choice(domains)
        jd_skills = _pick(_SKILL_POOLS[jd_domain], random.randint(5, 10))
        jd_role = jd_domain.replace("_", " ").title()
        jd_text = random.choice(_JD_TEMPLATES).format(
            role=jd_role, skills=", ".join(jd_skills), n=random.randint(2, 8)
        )

        if random.random() < 0.5:
            # ── POSITIVE: resume from same domain ──────────────────────
            overlap = random.randint(4, len(jd_skills))
            resume_skills = jd_skills[:overlap] + _pick(
                _SKILL_POOLS[jd_domain], random.randint(1, 4)
            )
            resume_skills = list(set(resume_skills))
            resume_text = random.choice(_RESUME_TEMPLATES).format(
                role=jd_role,
                skills=", ".join(resume_skills[:8]),
                extra=", ".join(resume_skills[8:]) or "various tools",
                n=random.randint(1, 10),
            )
            label = 1
        else:
            # ── NEGATIVE: resume from a different domain ───────────────
            other_domain = random.choice([d for d in domains if d != jd_domain])
            resume_skills = _pick(_SKILL_POOLS[other_domain], random.randint(5, 10))
            other_role = other_domain.replace("_", " ").title()
            resume_text = random.choice(_RESUME_TEMPLATES).format(
                role=other_role,
                skills=", ".join(resume_skills[:8]),
                extra=", ".join(resume_skills[8:]) or "various tools",
                n=random.randint(1, 10),
            )
            label = 0

        combined = clean_text(jd_text + " " + resume_text)
        texts.append(combined)
        labels.append(label)

    return texts, labels


# ════════════════════════════════════════════════════════════════════════════
# 2.  MODEL TRAINING
# ════════════════════════════════════════════════════════════════════════════

class ResumeMatcherModel:
    """Wraps TF-IDF + Logistic Regression for resume ↔ JD matching."""

    def __init__(self):
        self.vectorizer = TfidfVectorizer(
            max_features=5000,
            ngram_range=(1, 2),
            sublinear_tf=True,
        )
        self.classifier = LogisticRegression(
            max_iter=1000,
            C=1.0,
            solver="lbfgs",
            class_weight="balanced",
        )
        self._is_trained = False
        self._cv_score: float | None = None

    # ── train ──────────────────────────────────────────────────────────
    def train(self, texts: list[str] | None = None, labels: list[int] | None = None):
        """Train on supplied data or auto-generated synthetic data."""
        if texts is None or labels is None:
            texts, labels = generate_training_data()

        X = self.vectorizer.fit_transform(texts)
        y = np.array(labels)

        # Quick cross-val to report quality
        scores = cross_val_score(self.classifier, X, y, cv=5, scoring="accuracy")
        self._cv_score = float(scores.mean())

        self.classifier.fit(X, y)
        self._is_trained = True

    @property
    def cv_accuracy(self) -> float | None:
        return self._cv_score

    # ── predict ────────────────────────────────────────────────────────
    def predict(self, resume: str, job_description: str) -> dict:
        """
        Return a dict with:
          • match_score   (0-100 float)
          • prediction    (1 = fit, 0 = not fit)
          • label         ("Good Fit" / "Not Fit")
          • top_keywords  list[(word, tfidf_weight)]
        """
        if not self._is_trained:
            self.train()

        combined_clean = clean_text(resume + " " + job_description)
        X = self.vectorizer.transform([combined_clean])

        proba = self.classifier.predict_proba(X)[0]
        fit_prob = float(proba[1]) * 100  # probability of class 1

        prediction = int(self.classifier.predict(X)[0])
        label = "Good Fit ✅" if prediction == 1 else "Not Fit ❌"

        # ── Top keywords via TF-IDF weights ────────────────────────────
        feature_names = self.vectorizer.get_feature_names_out()
        tfidf_scores = X.toarray().flatten()
        top_indices = tfidf_scores.argsort()[::-1][:15]
        top_keywords = [
            (feature_names[i], round(float(tfidf_scores[i]), 4))
            for i in top_indices
            if tfidf_scores[i] > 0
        ]

        return {
            "match_score": round(fit_prob, 2),
            "prediction": prediction,
            "label": label,
            "top_keywords": top_keywords,
        }

    # ── keyword extraction (standalone) ────────────────────────────────
    def extract_skills(self, text: str, top_n: int = 10) -> list[tuple[str, float]]:
        """Extract the most important keywords from a single text block."""
        if not self._is_trained:
            self.train()

        cleaned = clean_text(text)
        X = self.vectorizer.transform([cleaned])
        feature_names = self.vectorizer.get_feature_names_out()
        scores = X.toarray().flatten()
        top_idx = scores.argsort()[::-1][:top_n]
        return [
            (feature_names[i], round(float(scores[i]), 4))
            for i in top_idx
            if scores[i] > 0
        ]
