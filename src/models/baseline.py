"""Baseline: TF-IDF + Logistic Regression (sklearn)."""

import pickle
from pathlib import Path
from typing import Optional

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline


class BaselineTFIDF:
    """TF-IDF vectorizer + Logistic Regression for binary risk prediction."""

    def __init__(
        self,
        max_features: int = 10000,
        min_df: int = 2,
        max_iter: int = 500,
        random_state: int = 42,
    ):
        self.pipeline = Pipeline(
            [
                (
                    "tfidf",
                    TfidfVectorizer(
                        max_features=max_features,
                        min_df=min_df,
                        ngram_range=(1, 2),
                        strip_accents="unicode",
                        sublinear_tf=True,
                    ),
                ),
                (
                    "clf",
                    LogisticRegression(
                        max_iter=max_iter,
                        random_state=random_state,
                        class_weight="balanced",
                    ),
                ),
            ]
        )

    def fit(self, texts: list[str], labels: list[int]) -> "BaselineTFIDF":
        self.pipeline.fit(texts, labels)
        return self

    def predict(self, texts: list[str]) -> np.ndarray:
        return self.pipeline.predict(texts)

    def predict_proba(self, texts: list[str]) -> np.ndarray:
        return self.pipeline.predict_proba(texts)[:, 1]

    def save(self, path: Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "wb") as f:
            pickle.dump(self.pipeline, f)

    @classmethod
    def load(cls, path: Path) -> "BaselineTFIDF":
        with open(path, "rb") as f:
            pipeline = pickle.load(f)
        obj = cls()
        obj.pipeline = pipeline
        return obj
