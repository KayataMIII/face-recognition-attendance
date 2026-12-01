"""Pencocokan embedding dengan wajah terdaftar (murni NumPy -> mudah diuji)."""
from dataclasses import dataclass

import numpy as np

from . import config


@dataclass
class MatchResult:
    name: str
    score: float      # kemiripan kosinus kandidat terbaik (BUKAN probabilitas)
    is_known: bool


def cosine_similarity(a: np.ndarray, b: np.ndarray) -> float:
    na, nb = np.linalg.norm(a), np.linalg.norm(b)
    if na == 0 or nb == 0:
        return 0.0
    return float(np.dot(a, b) / (na * nb))


def match(embedding: np.ndarray, samples: dict, threshold: float = config.MATCH_THRESHOLD) -> MatchResult:
    """samples: {nama: [embedding, ...]}. Ambil skor tertinggi per orang, lalu orang terbaik."""
    best_name, best_score = None, -1.0
    for name, embeddings in samples.items():
        for ref in embeddings:
            s = cosine_similarity(embedding, ref)
            if s > best_score:
                best_name, best_score = name, s
    if best_name is None:
        return MatchResult(config.UNKNOWN_LABEL, 0.0, False)
    if best_score >= threshold:
        return MatchResult(best_name, best_score, True)
    return MatchResult(config.UNKNOWN_LABEL, best_score, False)
