"""Stateless title and genre vectors. No vocabulary is fitted on future films."""

import re
import numpy as np
from sklearn.feature_extraction.text import HashingVectorizer
from sklearn.preprocessing import normalize

GENRES = sorted(
    "Action Adventure Animation Children Comedy Crime Documentary Drama Fantasy Film-Noir Horror IMAX Musical Mystery Romance Sci-Fi Thriller War Western".split()
)
HASH = HashingVectorizer(
    n_features=108, alternate_sign=True, norm="l2", ngram_range=(1, 2)
)


def genre_mask(genres):
    return np.asarray(
        [g in genres for g in GENRES] + [not set(genres).intersection(GENRES)],
        dtype="float32",
    )


def encode(movies, semantic_model=None):
    titles = [re.sub(r"\s*\(\d{4}\)\s*$", "", m["title"]) for m in movies]
    genres = normalize(np.stack([genre_mask(m["genres"]) for m in movies]))
    if semantic_model:
        from sentence_transformers import SentenceTransformer

        encoder = SentenceTransformer(
            semantic_model, device="cpu", local_files_only=True
        )
        texts = [f"{t}. {' '.join(m['genres'])}" for t, m in zip(titles, movies)]
        terms = encoder.encode(
            texts, normalize_embeddings=True, show_progress_bar=False
        )
    else:
        terms = HASH.transform(titles).toarray()
    return np.ascontiguousarray(
        normalize(np.hstack([genres, 0.48 * terms])), dtype="float32"
    )
