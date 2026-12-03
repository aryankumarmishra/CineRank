from threading import RLock
import faiss
import numpy as np
import torch
from scipy.sparse import csr_matrix
from sqlalchemy import text
from . import artifacts
from .content import encode
from .db import catalog
from .engine import Engine

LOCK = RLock()
snapshot_key = None
snapshot = None
torch.set_num_threads(1)


def get_snapshot(conn):
    global snapshot, snapshot_key
    faiss.omp_set_num_threads(1)
    current = artifacts.root() / "CURRENT"
    try:
        tag = current.read_text().strip()
    except OSError:
        tag = None
    rev = conn.scalar(text("SELECT revision FROM catalog_state WHERE id=1"))
    key = (str(artifacts.root().resolve()), tag, rev)
    with LOCK:
        if key != snapshot_key:
            movies = catalog(conn)
            ready = artifacts.load(movies) if movies else None
            if ready:
                snapshot = ready
            else:
                cfg = dict(version=None, selected="content", weights=[0, 1, 0, 0])
                fallback = None
                if movies:
                    counts = dict(
                        conn.execute(
                            text("""SELECT movie_id, count(*) FROM interactions
                        WHERE rating>=4 GROUP BY movie_id""")
                        )
                        .tuples()
                        .all()
                    )
                    blank = np.zeros((len(movies), 1), np.float32)
                    user = np.zeros((0, 1), np.float32)
                    fallback = Engine(
                        movies,
                        [],
                        dict(item=blank, user=user, mf_item=blank, mf_user=user),
                        encode(movies),
                        np.array([counts.get(m["id"], 0) for m in movies]),
                        csr_matrix((0, len(movies)), dtype=np.float32),
                    )
                snapshot = fallback, cfg
            snapshot_key = key
        return *snapshot, rev


def reason(q, i, genres, fallback):
    m = q.e.movies[i]
    if q.strategy == "genre_onboarding":
        overlap = [g for g in genres if g in m["genres"]]
        return (
            f"Matches your {', '.join(overlap)} preference."
            if overlap
            else "Popular across the catalog."
        )
    if q.strategy == "popularity":
        return "Frequently rated 4 stars or higher by other viewers."
    if q.liked:
        overlap = [
            (g, sum(g in q.e.movies[j]["genres"] for j in q.liked)) for g in m["genres"]
        ]
        g, count = max(overlap, key=lambda t: t[1], default=("", 0))
        if count:
            return f"Shares {g} with {count} film{'s' if count != 1 else ''} you liked."
    if i in q.collab and not fallback:
        return "Suggested by your collaborative taste profile."
    return "Popular among viewers in the catalog."


def recommend(e, cfg, uid, hist, genres, limit):
    base = dict(
        user_id=uid,
        version=cfg["version"],
        ranker=cfg["selected"],
        history_count=len(set(m for m, _ in hist)),
        catalog_size=len(e.movies) if e else 0,
    )
    if e is None:
        return {**base, "strategy": "empty_catalog", "candidate_count": 0, "items": []}
    q = e.query(uid, hist, genres)
    pool, ranked = q.ranking(cfg["selected"], np.asarray(cfg["weights"]))
    fallback = not cfg["version"]
    strategy = q.strategy
    if fallback:
        strategy = ("content" if strategy == "hybrid" else strategy) + "_fallback"
    items = []
    for rank, i in enumerate(ranked[:limit], 1):
        sources = [
            name
            for name, ids in [
                ("collaborative", q.collab),
                ("content", q.sim),
                ("popularity", q.pop),
            ]
            if i in ids
        ]
        items.append(
            {
                **e.movies[i],
                "rank": rank,
                "reason": reason(q, i, genres, fallback),
                "sources": sources,
            }
        )
    return {**base, "strategy": strategy, "candidate_count": len(pool), "items": items}
