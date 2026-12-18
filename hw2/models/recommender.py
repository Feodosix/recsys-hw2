"""A compact, reproducible i2i -> relevance -> attractiveness pipeline."""
from __future__ import annotations

import math
import re
from collections import defaultdict
from dataclasses import dataclass
from functools import lru_cache
from typing import Dict, Iterable, Mapping, Sequence

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import NearestNeighbors

from .data import ItemMeta, positive_history

_TOKEN_RE = re.compile(r"[\w-]+", flags=re.UNICODE)


@lru_cache(maxsize=200_000)
def _tokens(text: str) -> frozenset[str]:
    return frozenset(_TOKEN_RE.findall(text.lower()))


@dataclass
class ItemKNNIndex:
    item_ids: list[str]
    matrix: object
    vectorizer: TfidfVectorizer
    knn: NearestNeighbors

    @classmethod
    def fit(cls, items: Mapping[str, ItemMeta], max_features: int = 30_000) -> "ItemKNNIndex":
        item_ids = sorted(items)
        texts = [f"{items[item].title} {items[item].content[:2_000]}" for item in item_ids]
        vectorizer = TfidfVectorizer(lowercase=True, min_df=1, max_features=max_features, sublinear_tf=True)
        matrix = vectorizer.fit_transform(texts)
        knn = NearestNeighbors(metric="cosine", algorithm="brute")
        knn.fit(matrix)
        return cls(item_ids=item_ids, matrix=matrix, vectorizer=vectorizer, knn=knn)

    def build_i2i(self, k: int = 50) -> Dict[str, list[dict[str, float | str]]]:
        if not self.item_ids:
            return {}
        n_neighbors = min(k + 1, len(self.item_ids))
        distances, indices = self.knn.kneighbors(self.matrix, n_neighbors=n_neighbors)
        result: Dict[str, list[dict[str, float | str]]] = {}
        for row, item_id in enumerate(self.item_ids):
            pairs = []
            for distance, idx in zip(distances[row], indices[row]):
                candidate = self.item_ids[int(idx)]
                if candidate == item_id:
                    continue
                pairs.append({"item_id": candidate, "similarity": float(1.0 - distance)})
            result[item_id] = pairs[:k]
        return result

    def similarity(self, left: str, right: str) -> float:
        try:
            i = self.item_ids.index(left)
            j = self.item_ids.index(right)
        except ValueError:
            return 0.0
        return float(self.matrix[i].multiply(self.matrix[j]).sum())


def pair_features(
    anchor: str,
    candidate: str,
    items: Mapping[str, ItemMeta],
    popularity: Mapping[str, int] | None = None,
    similarity: float = 0.0,
) -> list[float]:
    a = items.get(anchor)
    c = items.get(candidate)
    at = _tokens(f"{a.title} {a.content[:2_000]}") if a else set()
    ct = _tokens(f"{c.title} {c.content[:2_000]}") if c else set()
    jaccard = len(at & ct) / max(1, len(at | ct))
    pop = math.log1p(max(0, int((popularity or {}).get(candidate, 0))))
    title_len = float(len(c.title)) if c else 0.0
    return [float(similarity), float(jaccard), pop, title_len]


class RelevanceModel:
    """Logistic relevance model trained on automatic text-similarity labels."""

    def __init__(self, threshold: float = 0.5):
        self.threshold = threshold
        self.model: LogisticRegression | None = None

    def fit(self, X: Sequence[Sequence[float]], y: Sequence[int]) -> "RelevanceModel":
        values = np.asarray(y, dtype=int)
        if len(np.unique(values)) >= 2:
            self.model = LogisticRegression(max_iter=300, class_weight="balanced", random_state=42)
            self.model.fit(np.asarray(X, dtype=float), values)
        return self

    def predict_score(self, X: Sequence[Sequence[float]]) -> np.ndarray:
        arr = np.asarray(X, dtype=float)
        if self.model is None:
            return np.clip(0.7 * arr[:, 0] + 0.3 * arr[:, 1], 0.0, 1.0)
        return self.model.predict_proba(arr)[:, 1]


def fit_relevance_model(
    i2i: Mapping[str, Sequence[Mapping[str, float | str]]],
    items: Mapping[str, ItemMeta],
    popularity: Mapping[str, int] | None = None,
) -> RelevanceModel:
    X: list[list[float]] = []
    y: list[int] = []
    for anchor, candidates in i2i.items():
        for pair in candidates:
            candidate = str(pair["item_id"])
            features = pair_features(anchor, candidate, items, popularity, float(pair.get("similarity", 0.0)))
            # Automatic label from lexical and embedding similarity.
            label = int(features[0] >= 0.25 or features[1] >= 0.08)
            X.append(features)
            y.append(label)
    return RelevanceModel().fit(X, y)


def filter_i2i(
    i2i: Mapping[str, Sequence[Mapping[str, float | str]]],
    items: Mapping[str, ItemMeta],
    model: RelevanceModel,
    popularity: Mapping[str, int] | None = None,
    min_score: float = 0.5,
) -> Dict[str, list[dict[str, float | str]]]:
    result: Dict[str, list[dict[str, float | str]]] = {}
    for anchor, candidates in i2i.items():
        rows = []
        features = [pair_features(anchor, str(p["item_id"]), items, popularity, float(p.get("similarity", 0.0))) for p in candidates]
        scores = model.predict_score(features) if features else np.array([])
        for pair, score in zip(candidates, scores):
            if float(score) >= min_score:
                rows.append({"item_id": str(pair["item_id"]), "similarity": float(pair.get("similarity", 0.0)), "relevance": float(score)})
        result[anchor] = rows
    return result


@dataclass
class AttractivenessModel:
    model: HistGradientBoostingClassifier | None = None
    popularity_median: float = 0.0

    def fit(self, X: Sequence[Sequence[float]], y: Sequence[int]) -> "AttractivenessModel":
        values = np.asarray(y, dtype=int)
        if len(values) and len(np.unique(values)) >= 2:
            self.model = HistGradientBoostingClassifier(max_iter=100, learning_rate=0.08, max_leaf_nodes=15, random_state=42)
            self.model.fit(np.asarray(X, dtype=float), values)
        return self

    def predict_score(self, X: Sequence[Sequence[float]]) -> np.ndarray:
        arr = np.asarray(X, dtype=float)
        if self.model is None:
            return arr[:, 0] + 0.05 * arr[:, 2]
        return self.model.predict_proba(arr)[:, 1]


def _candidate_features(pair: Mapping[str, float | str], popularity: Mapping[str, int]) -> list[float]:
    item_id = str(pair["item_id"])
    return [float(pair.get("relevance", pair.get("similarity", 0.0))), float(pair.get("similarity", 0.0)), math.log1p(max(0, int(popularity.get(item_id, 0))))]


def fit_attractiveness_model(
    histories: Mapping[str, Mapping[str, int]],
    i2i: Mapping[str, Sequence[Mapping[str, float | str]]],
    popularity: Mapping[str, int],
) -> AttractivenessModel:
    X: list[list[float]] = []
    y: list[int] = []
    for user_id, ratings in histories.items():
        history = positive_history(ratings)
        for anchor in history:
            for pair in i2i.get(anchor, []):
                item_id = str(pair["item_id"])
                if item_id in ratings:
                    X.append(_candidate_features(pair, popularity))
                    y.append(int(ratings[item_id]))
    return AttractivenessModel().fit(X, y)


def recommend_for_user(
    ratings: Mapping[str, int],
    i2i: Mapping[str, Sequence[Mapping[str, float | str]]],
    popularity: Mapping[str, int],
    attractiveness: AttractivenessModel,
    k: int = 10,
) -> list[str]:
    history = set(positive_history(ratings))
    best: dict[str, dict[str, float | str]] = {}
    for anchor in history:
        for pair in i2i.get(anchor, []):
            item_id = str(pair["item_id"])
            if item_id in history:
                continue
            current = best.get(item_id)
            if current is None or float(pair.get("relevance", pair.get("similarity", 0.0))) > float(current.get("relevance", current.get("similarity", 0.0))):
                best[item_id] = dict(pair)
    if not best:
        return []
    items = list(best)
    X = [_candidate_features(best[item], popularity) for item in items]
    scores = attractiveness.predict_score(X)
    order = np.argsort(-scores, kind="stable")[:k]
    return [items[int(i)] for i in order]


def recommend_by_relevance(
    ratings: Mapping[str, int],
    i2i: Mapping[str, Sequence[Mapping[str, float | str]]],
    k: int = 10,
) -> list[str]:
    """Aggregate user candidates and order them by the relevance score."""
    history = set(positive_history(ratings))
    best: dict[str, dict[str, float | str]] = {}
    for anchor in history:
        for pair in i2i.get(anchor, []):
            item_id = str(pair["item_id"])
            if item_id in history:
                continue
            score = float(pair.get("relevance", pair.get("similarity", 0.0)))
            if item_id not in best or score > float(best[item_id].get("relevance", best[item_id].get("similarity", 0.0))):
                best[item_id] = dict(pair)
    return [item for item, _ in sorted(best.items(), key=lambda x: -float(x[1].get("relevance", x[1].get("similarity", 0.0))))[:k]]


def recommend_by_popularity(
    ratings: Mapping[str, int],
    popularity: Mapping[str, int],
    k: int = 10,
) -> list[str]:
    """Global popularity baseline, excluding objects already liked by the user."""
    history = set(positive_history(ratings))
    return [item for item, _ in sorted(popularity.items(), key=lambda x: (-int(x[1]), str(x[0]))) if item not in history][:k]


def recall_at_k(recommendations: Sequence[str], targets: Iterable[str], k: int = 10) -> float:
    target_set = set(targets)
    if not target_set:
        return float("nan")
    return len(set(recommendations[:k]) & target_set) / len(target_set)


def ndcg_at_k(recommendations: Sequence[str], targets: Iterable[str], k: int = 10) -> float:
    target_set = set(targets)
    if not target_set:
        return float("nan")
    dcg = 0.0
    for rank, item in enumerate(recommendations[:k], start=1):
        if item in target_set:
            dcg += 1.0 / math.log2(rank + 1)
    ideal = sum(1.0 / math.log2(rank + 1) for rank in range(1, min(k, len(target_set)) + 1))
    return dcg / ideal if ideal else 0.0
