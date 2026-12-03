from collections import defaultdict
from dataclasses import dataclass
import numpy as np
from .engine import POSITIVE

METHODS = [
    "popularity",
    "content",
    "user_knn",
    "item_knn",
    "matrix_factorization",
    "neural_cf",
    "collaborative",
    "weighted",
    "learned",
]
GROUPS = ["all", "established", "sparse", "cold"]


def cutoff(frame, fraction):
    return int(frame.ts.sort_values().iloc[int(len(frame) * fraction)])


def split(frame):
    a, b = cutoff(frame, 0.70), cutoff(frame, 0.85)
    parts = [
        frame[frame.ts < a],
        frame[(frame.ts >= a) & (frame.ts < b)],
        frame[frame.ts >= b],
    ]
    if any(p.empty for p in parts):
        raise ValueError("Need three nonempty, disjoint timestamp windows")
    return parts


@dataclass
class Case:
    user: int
    ts: int
    group: str
    history: list
    truth: set


def make_cases(before, window, eligible, training=False):
    """Advance histories only after evaluating each tied timestamp batch."""
    prior = defaultdict(list)
    for u, i, r in before[["user_id", "movie_id", "rating"]].itertuples(
        index=False, name=None
    ):
        prior[u].append((i, r))
    cases = []
    for uid, frame in window.groupby("user_id", sort=True):
        events = list(frame.sort_values(["ts", "movie_id"]).itertuples(index=False))
        times = np.array([e.ts for e in events])
        hist = prior[uid].copy()
        seen = {i for i, _ in hist}
        used, next_example, p = set(), 0, 0
        while p < len(events):
            end = int(np.searchsorted(times, times[p], side="right"))
            n_seen = len(seen)
            group = "established" if n_seen >= 5 else ("sparse" if n_seen else "cold")
            if (training and p >= next_example) or (not training and group not in used):
                last = int(
                    np.searchsorted(
                        times, times[min(p + 19, len(times) - 1)], side="right"
                    )
                )
                truth = {
                    e.movie_id
                    for e in events[p:last]
                    if e.rating >= POSITIVE
                    and e.movie_id in eligible
                    and e.movie_id not in seen
                }
                if truth:
                    cases.append(
                        Case(int(uid), int(times[p]), group, hist.copy(), truth)
                    )
                    used.add(group)
                    next_example = p + 20
            for e in events[p:end]:
                hist.append((e.movie_id, e.rating))
                seen.add(e.movie_id)
            p = end
            if not training and len(used) == 3:
                break
    return cases


def metrics(pool, ranked, truth):
    discounts = 1 / np.log2(np.arange(2, 12))
    dcg = sum(discounts[j] for j, i in enumerate(ranked[:10]) if i in truth)
    return np.array(
        [
            len(set(pool[:100]) & truth) / len(truth),
            len(set(ranked[:10]) & truth) / len(truth),
            dcg / discounts[: min(10, len(truth))].sum(),
        ]
    )


def evaluate(engine, cases, methods, weights):
    results = {g: {m: [] for m in methods} for g in GROUPS}
    for c in cases:
        q = engine.query(c.user, c.history)
        truth = {engine.items[i] for i in c.truth}
        for m in methods:
            pool, ranked = q.ranking(m, weights)
            value = metrics(pool, ranked, truth)
            for g in ("all", c.group):
                results[g][m].append(value)
    return {
        g: {
            m: dict(
                cases=len(rows),
                **dict(
                    zip(
                        ("candidate_recall_100", "recall_10", "ndcg_10"),
                        np.mean(rows, axis=0).tolist() if rows else [None] * 3,
                    )
                ),
            )
            for m, rows in tbl.items()
        }
        for g, tbl in results.items()
    }


def ranking_examples(engine, cases):
    x, y = [], []
    rng = np.random.default_rng(17)
    for c in cases:
        q = engine.query(c.user, c.history)
        if q.strategy != "hybrid":
            continue
        truth = {engine.items[i] for i in c.truth}
        pos = [i for i in q.pool if i in truth]
        neg = [i for i in q.pool if i not in truth]
        if pos and neg:
            neg = rng.choice(neg, min(len(neg), 8 * len(pos)), replace=False).tolist()
            x.extend(q.features(pos + neg))
            y.extend([1.0] * len(pos) + [0.0] * len(neg))
    return x, y
