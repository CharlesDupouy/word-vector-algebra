"""Static whole-word embedding engine for vector arithmetic and k-NN retrieval."""

from __future__ import annotations

import difflib
import gzip
import json
import math
import re
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import numpy as np

GLOVE_URL = (
    "https://github.com/piskvorky/gensim-data/releases/download/"
    "glove-wiki-gigaword-100/glove-wiki-gigaword-100.gz"
)
WORD_PATTERN = re.compile(r"^[a-z]+(?:[-'][a-z]+)*$")
VECTOR_DIM = 100
DEFAULT_DATA_DIR = Path(__file__).resolve().parent / "data"


@dataclass(frozen=True)
class Term:
    """Single signed, weighted word operand in a vector arithmetic expression."""

    word: str
    sign: int = 1
    weight: float = 1.0


class WordEmbeddingEngine:
    """Loads GloVe whole-word vectors and performs linear arithmetic + k-NN lookup."""

    def __init__(self, data_dir: Path | str = DEFAULT_DATA_DIR) -> None:
        self.data_dir = Path(data_dir)
        self.gz_path = self.data_dir / "glove-wiki-gigaword-100.gz"
        self.npy_path = self.data_dir / "glove100_norm.npy"
        self.vocab_path = self.data_dir / "vocab.json"

        self.words: list[str] = []
        self.word_to_idx: dict[str, int] = {}
        self.vectors: np.ndarray = np.empty((0, VECTOR_DIM), dtype=np.float32)

    def load(self) -> None:
        """Load precomputed binary cache or build it from the GloVe archive."""
        self.data_dir.mkdir(parents=True, exist_ok=True)
        if not (self.npy_path.exists() and self.vocab_path.exists()):
            self._build_cache()

        with self.vocab_path.open("r", encoding="utf-8") as f:
            self.words = json.load(f)
        self.word_to_idx = {w: i for i, w in enumerate(self.words)}
        self.vectors = np.load(self.npy_path)

    def _build_cache(self) -> None:
        """Download GloVe if needed, filter to clean words, unit-normalize, and cache."""
        if not self.gz_path.exists():
            urllib.request.urlretrieve(GLOVE_URL, self.gz_path)

        words: list[str] = []
        rows: list[np.ndarray] = []
        with gzip.open(self.gz_path, "rt", encoding="utf-8") as f:
            for line in f:
                parts = line.rstrip().split(" ")
                word = parts[0]
                if len(parts) == VECTOR_DIM + 1 and WORD_PATTERN.match(word):
                    words.append(word)
                    rows.append(
                        np.fromiter(
                            (float(x) for x in parts[1:]),
                            dtype=np.float32,
                            count=VECTOR_DIM,
                        )
                    )

        matrix = np.vstack(rows)
        norms = np.linalg.norm(matrix, axis=1, keepdims=True)
        normalized = (matrix / np.maximum(norms, 1e-12)).astype(np.float32)

        np.save(self.npy_path, normalized)
        with self.vocab_path.open("w", encoding="utf-8") as f:
            json.dump(words, f)

    def suggest(self, prefix: str, limit: int = 8) -> list[str]:
        """Return clean vocabulary words matching prefix, ordered by corpus frequency."""
        q = prefix.strip().lower()
        if not q:
            return []

        exact = [q] if q in self.word_to_idx else []
        prefix_matches: list[str] = []
        for w in self.words:
            if w != q and w.startswith(q):
                prefix_matches.append(w)
                if len(exact) + len(prefix_matches) >= limit:
                    break

        results = exact + prefix_matches
        if len(results) < limit:
            seen = set(results)
            for w in self.words[:80000]:
                if q in w and w not in seen:
                    results.append(w)
                    seen.add(w)
                    if len(results) >= limit:
                        break
        return results[:limit]

    def closest_vocabulary_hints(self, word: str, n: int = 4) -> list[str]:
        """Suggest near-miss words from the most frequent vocabulary tier."""
        return difflib.get_close_matches(word.lower(), self.words[:60000], n=n, cutoff=0.6)

    def _top_k_from_vector(
        self,
        unit_query: np.ndarray,
        k: int,
        exclude_indices: set[int],
        metric: str = "cosine",
    ) -> tuple[list[dict], dict]:
        """Retrieve top-k neighbors and raw 1-NN reference for comparison."""
        sims = self.vectors @ unit_query

        # Capture raw 1-NN before input exclusion so users can see input snap-back.
        raw_idx = int(np.argmax(sims))
        raw_sim = float(sims[raw_idx])
        raw_top1 = {
            "word": self.words[raw_idx],
            "cosine": round(raw_sim, 4),
            "euclidean_distance": round(math.sqrt(max(0.0, 2.0 - 2.0 * raw_sim)), 4),
            "is_input": raw_idx in exclude_indices,
        }

        if exclude_indices:
            sims_filtered = sims.copy()
            for idx in exclude_indices:
                sims_filtered[idx] = -2.0
        else:
            sims_filtered = sims

        k_clamped = max(1, min(k, len(self.words) - len(exclude_indices)))
        if metric == "euclidean":
            # On unit vectors, L2^2 = 2 - 2*cos(theta); sorting by -cos is equivalent.
            pass

        top_indices = np.argpartition(sims_filtered, -k_clamped)[-k_clamped:]
        top_indices = top_indices[np.argsort(-sims_filtered[top_indices])]

        neighbors = []
        for rank, idx in enumerate(top_indices, start=1):
            cos_val = float(sims[idx])
            l2_val = math.sqrt(max(0.0, 2.0 - 2.0 * cos_val))
            neighbors.append(
                {
                    "rank": rank,
                    "word": self.words[int(idx)],
                    "cosine": round(cos_val, 4),
                    "euclidean_distance": round(l2_val, 4),
                    "is_input": int(idx) in exclude_indices,
                }
            )
        return neighbors, raw_top1

    def _project_pca_2d(
        self,
        terms: list[Term],
        result_unit: np.ndarray,
        neighbors: list[dict],
    ) -> dict:
        """Project active operand vectors, resultant vector, and k-NN into 2D PCA space."""
        points: list[tuple[str, str, np.ndarray]] = []
        seen_keys: set[tuple[str, str]] = set()

        for t in terms:
            role = "add" if t.sign > 0 else "sub"
            key = (role, t.word)
            if key not in seen_keys:
                seen_keys.add(key)
                points.append((t.word, role, self.vectors[self.word_to_idx[t.word]]))

        points.append(("Resultant", "resultant", result_unit))

        input_words = {t.word for t in terms}
        for nb in neighbors:
            w = nb["word"]
            if w not in input_words:
                points.append((w, "neighbor", self.vectors[self.word_to_idx[w]]))

        matrix = np.vstack([p[2] for p in points]).astype(np.float64)
        mean = matrix.mean(axis=0, keepdims=True)
        centered = matrix - mean

        if centered.shape[0] < 2 or np.allclose(centered, 0.0):
            coords = np.zeros((centered.shape[0], 2), dtype=np.float64)
            explained = [0.0, 0.0]
        else:
            u, s, _vt = np.linalg.svd(centered, full_matrices=False)
            total_var = float(np.sum(s ** 2)) or 1.0
            dims = min(2, u.shape[1])
            coords = np.zeros((centered.shape[0], 2), dtype=np.float64)
            coords[:, :dims] = u[:, :dims] * s[:dims]
            explained = [
                round(float((s[0] ** 2) / total_var * 100.0), 1) if dims >= 1 else 0.0,
                round(float((s[1] ** 2) / total_var * 100.0), 1) if dims >= 2 else 0.0,
            ]

        return {
            "explained_variance_pct": explained,
            "points": [
                {
                    "label": label,
                    "role": role,
                    "x": round(float(coords[i, 0]), 4),
                    "y": round(float(coords[i, 1]), 4),
                }
                for i, (label, role, _) in enumerate(points)
            ],
        }

    def arithmetic(
        self,
        terms: Iterable[Term],
        k: int = 8,
        exclude_inputs: bool = True,
        metric: str = "cosine",
    ) -> dict:
        """Compute signed linear combination of word vectors and retrieve k-NN."""
        clean_terms = [
            Term(
                word=t.word.strip().lower(),
                sign=1 if t.sign >= 0 else -1,
                weight=float(t.weight),
            )
            for t in terms
            if t.word.strip()
        ]
        if not clean_terms:
            return {"ok": False, "error": "Add at least one word to calculate."}

        unknown = []
        for t in clean_terms:
            if t.word not in self.word_to_idx:
                unknown.append(
                    {
                        "word": t.word,
                        "suggestions": self.closest_vocabulary_hints(t.word),
                    }
                )
        if unknown:
            return {
                "ok": False,
                "error": "One or more words are outside the GloVe vocabulary.",
                "unknown_words": unknown,
            }

        result = np.zeros(VECTOR_DIM, dtype=np.float32)
        input_indices: set[int] = set()
        for t in clean_terms:
            idx = self.word_to_idx[t.word]
            input_indices.add(idx)
            result += (t.sign * t.weight) * self.vectors[idx]

        norm = float(np.linalg.norm(result))
        if norm < 1e-6:
            return {
                "ok": False,
                "error": (
                    "The expression vectors cancelled out to zero (norm ≈ 0). "
                    "Add another word or change a sign."
                ),
            }

        result_unit = (result / norm).astype(np.float32)
        exclude = input_indices if exclude_inputs else set()
        neighbors, raw_top1 = self._top_k_from_vector(
            result_unit, k=k, exclude_indices=exclude, metric=metric
        )
        projection = self._project_pca_2d(clean_terms, result_unit, neighbors)

        return {
            "ok": True,
            "expression": [
                {"word": t.word, "sign": t.sign, "weight": t.weight}
                for t in clean_terms
            ],
            "k": k,
            "exclude_inputs": exclude_inputs,
            "metric": metric,
            "result_norm": round(norm, 4),
            "top_result": neighbors[0] if neighbors else None,
            "raw_nn_without_exclusion": raw_top1,
            "neighbors": neighbors,
            "projection_2d": projection,
        }

    def word_neighbors(self, word: str, k: int = 10) -> dict:
        """Return nearest neighbors for a single word."""
        clean = word.strip().lower()
        if clean not in self.word_to_idx:
            return {
                "ok": False,
                "error": f"'{clean}' is not in vocabulary.",
                "unknown_words": [
                    {"word": clean, "suggestions": self.closest_vocabulary_hints(clean)}
                ],
            }
        idx = self.word_to_idx[clean]
        neighbors, _ = self._top_k_from_vector(
            self.vectors[idx], k=k, exclude_indices={idx}
        )
        return {"ok": True, "word": clean, "neighbors": neighbors}
