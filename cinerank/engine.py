"""Shared offline/online retrieval and ranking. All internal indices are catalog-local."""

from itertools import islice, zip_longest
import faiss
import numpy as np
import torch
from scipy.sparse import csr_matrix
from sklearn.preprocessing import normalize
from .content import encode, genre_mask
from .network import train_embeddings, fit_ncf, pairwise_batches

POSITIVE = 4
DEPTH = 100


def unit(vec):
    return vec / max(np.linalg.norm(vec), 1e-8)


def merge_candidates(lists, limit=DEPTH):
    result, used = [], set()
    for group in zip_longest(*lists):
        for i in group:
            if i is not None and i not in used:
                used.add(i)
                result.append(i)
                if len(result) == limit:
                    return result
    return result


def index(matrix, valid):
    rows = np.flatnonzero(valid)
    graph = faiss.IndexHNSWFlat(matrix.shape[1], 24, faiss.METRIC_INNER_PRODUCT)
    graph.hnsw.efConstruction = 80
    graph.hnsw.efSearch = 160
    graph.add(np.ascontiguousarray(matrix[rows]))
    return graph, rows


def nearest(search, query, seen, k):
    graph, rows = search
    if not len(rows) or not np.any(query):
        return []
    depth = min(len(rows), k + len(seen))
    _, ids = graph.search(
        np.ascontiguousarray(query.reshape(1, -1), dtype=np.float32), depth
    )
    return [int(rows[i]) for i in ids[0] if i >= 0 and rows[i] not in seen][:k]


class Engine:
    def __init__(
        self, movies, user_ids, vectors, metadata, counts, positives, model=None
    ):
        self.movies = movies
        self.items = {m["id"]: i for i, m in enumerate(movies)}
        self.users = {int(u): i for i, u in enumerate(user_ids)}
        self.v = vectors
        self.metadata = metadata
        self.genres = normalize(np.stack([genre_mask(m["genres"]) for m in movies]))
        self.counts = counts
        self.pop = np.log1p(counts) / max(1, np.log1p(counts.max()))
        self.pop_order = np.lexsort((np.array(list(self.items)), -counts))
        self.content_index = index(metadata, np.ones(len(movies), bool))
        self.cf_index = index(vectors["item"], counts > 0)
        self.ranker = model
        self.matrix = positives
        self.user_knn = (
            normalize(positives, axis=1) if positives.shape[0] else positives
        )
        self.item_knn = (
            normalize(positives, axis=0).tocsr() if positives.shape[0] else positives
        )

    def query(self, uid, history, genres=()):
        seen, liked = set(), []
        # A later rating supersedes an older opinion, while all ratings count as seen.
        for mid, rating in dict(history).items():
            i = self.items.get(mid)
            if i is not None:
                seen.add(i)
                if rating >= POSITIVE:
                    liked.append(i)
        u = self.users.get(uid)
        has_cf_user = u is not None and bool(
            self.matrix.indptr[u + 1] - self.matrix.indptr[u]
        )

        def preference(prefix):
            rows = [i for i in liked if self.counts[i]]
            emb = self.v[prefix + "item"]
            profile = (
                unit(emb[rows].mean(0)) if rows else np.zeros(emb.shape[1], np.float32)
            )
            if has_cf_user:
                profile = unit(self.v[prefix + "user"][u] + 0.45 * profile)
            return profile

        genre = (
            unit(genre_mask(genres))
            if genres
            else np.zeros(self.genres.shape[1], np.float32)
        )
        content = np.zeros(self.metadata.shape[1], np.float32)
        content[: len(genre)] = genre
        if liked:
            content = unit(content + unit(self.metadata[liked].mean(0)))
            genre = unit(genre + unit(self.genres[liked].mean(0)))
        strategy = (
            "hybrid"
            if liked or has_cf_user
            else ("genre_onboarding" if genres else "popularity")
        )
        return Query(
            self,
            seen,
            liked,
            preference(""),
            preference("mf_"),
            content,
            genre,
            strategy,
        )


class Query:
    def __init__(self, engine, seen, liked, cf, mf, content, genre, strategy):
        self.e, self.seen, self.liked = engine, seen, liked
        self.cf, self.mf, self.content, self.genre, self.strategy = (
            cf,
            mf,
            content,
            genre,
            strategy,
        )
        self.pop = list(
            islice((int(i) for i in engine.pop_order if i not in seen), DEPTH)
        )
        self.collab = nearest(engine.cf_index, cf, seen, DEPTH)
        self.sim = nearest(engine.content_index, content, seen, DEPTH)
        if strategy == "popularity":
            self.pool = self.pop
        elif strategy == "genre_onboarding":
            # Match stated genres first, with training-window popularity as a tie-breaker.
            self.pool = self.ordered(engine.genres @ genre + 0.15 * engine.pop)
        else:
            self.pool = merge_candidates([self.collab, self.sim, self.pop])

    def ordered(self, scores):
        scores = scores.copy()
        if self.seen:
            scores[list(self.seen)] = -np.inf
        ids = np.argsort(-scores, kind="stable")
        return [int(i) for i in ids[:DEPTH] if np.isfinite(scores[i])]

    def features(self, ids):
        e = self.e
        return np.ascontiguousarray(
            np.column_stack(
                [
                    np.maximum(0, e.v["item"][ids] @ self.cf) * (e.counts[ids] > 0),
                    np.maximum(0, e.metadata[ids] @ self.content),
                    e.pop[ids],
                    e.genres[ids] @ self.genre,
                ]
            ),
            dtype=np.float32,
        )

    def ranking(self, method, weights):
        if self.strategy != "hybrid":
            return self.pool, self.pool
        if method == "popularity":
            return self.pop, self.pop
        if method in ("content", "collaborative"):
            ids = (self.sim if method == "content" else self.collab) or self.pop
            return ids, ids
        if method in ("matrix_factorization", "neural_cf", "item_knn", "user_knn"):
            e = self.e
            if method in ("matrix_factorization", "neural_cf"):
                if not np.any(self.mf):
                    return self.pop, self.pop
                if method == "neural_cf":
                    with torch.inference_mode():
                        scores = e.ncf(
                            torch.from_numpy(self.mf), torch.from_numpy(e.v["mf_item"])
                        ).numpy()
                else:
                    scores = e.v["mf_item"] @ self.mf
                scores[e.counts == 0] = -np.inf
            elif self.liked:
                if method == "item_knn":
                    # Mean cosine item similarity computed without a dense item-item matrix.
                    scores = (
                        np.asarray(e.item_knn[:, self.liked].sum(1)).ravel()
                        @ e.item_knn
                    )
                else:
                    affinity = np.asarray(
                        e.user_knn[:, self.liked].sum(1)
                    ).ravel() / np.sqrt(len(self.liked))
                    neighbors = np.argsort(-affinity, kind="stable")[:40]
                    scores = affinity[neighbors] @ e.matrix[neighbors]
                if not np.any(scores):
                    return self.pop, self.pop
            else:
                return self.pop, self.pop
            ids = self.ordered(np.asarray(scores))
            return ids, ids
        x = self.features(self.pool)
        if method == "weighted":
            scores = x @ weights
        elif method == "learned":
            with torch.inference_mode():
                scores = self.e.ranker(torch.from_numpy(x)).detach().numpy().ravel()
        else:
            raise ValueError(f"Unknown method {method}")
        return self.pool, [self.pool[i] for i in np.argsort(-scores, kind="stable")]


def fit_snapshot(
    catalog, ratings, epochs, seed, semantic_model=None, include_ncf=False
):
    known = set(ratings.movie_id)
    movies = [m for m in catalog if m["id"] in known]
    mi = {m["id"]: i for i, m in enumerate(movies)}
    users = np.sort(ratings.user_id.unique())
    ui = {u: i for i, u in enumerate(users)}
    seen = [set() for _ in users]
    pairs = []
    for uid, mid, rating in (
        ratings[["user_id", "movie_id", "rating"]]
        .drop_duplicates(["user_id", "movie_id"], keep="last")
        .itertuples(index=False, name=None)
    ):
        u, i = ui[uid], mi[mid]
        seen[u].add(i)
        if rating >= POSITIVE:
            pairs.append((u, i))
    uu, ii = np.array(pairs).T
    matrix = csr_matrix(
        (np.ones(len(uu), np.float32), (uu, ii)), shape=(len(users), len(movies))
    )
    counts = np.bincount(ii, minlength=len(movies))
    vectors, checkpoints = {}, {}
    for neural, prefix in [(True, ""), (False, "mf_")]:
        net, ue, ie = train_embeddings(
            pairs, seen, len(users), len(movies), epochs, seed, neural
        )
        vectors[prefix + "user"], vectors[prefix + "item"] = ue, ie
        checkpoints[prefix + "tower"] = net.state_dict()
    result = Engine(
        movies, users, vectors, encode(movies, semantic_model), counts, matrix
    )
    if include_ncf:
        batches = pairwise_batches(pairs, seen, len(movies), epochs, seed)
        result.ncf = fit_ncf(vectors["mf_user"], vectors["mf_item"], batches, seed)
        checkpoints["neural_cf"] = result.ncf.state_dict()
    return result, checkpoints
