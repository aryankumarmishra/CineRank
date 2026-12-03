import numpy as np
import pandas as pd
from cinerank.engine import merge_candidates, fit_snapshot
from cinerank.evaluate import make_cases, split, metrics
from cinerank.data import read_movies, rating_chunks
from conftest import FIXTURE


def test_timestamps_stay_together():
    frame = pd.DataFrame({"ts": [1] * 4 + [2] * 4 + [3] * 4 + [4] * 4 + [5] * 4})
    a, b, c = split(frame)
    assert a.ts.max() < b.ts.min() <= b.ts.max() < c.ts.min()
    assert len(a) + len(b) + len(c) == len(frame)


def test_cases_only_observe_strict_past_and_fixed_catalog():
    columns = ["user_id", "movie_id", "rating", "ts"]
    before = pd.DataFrame([(1, 10, 2, 1)], columns=columns)
    window = pd.DataFrame(
        [(1, 11, 5, 2), (1, 12, 4, 2), (1, 99, 5, 3), (1, 10, 5, 3), (2, 12, 5, 4)],
        columns=columns,
    )
    cases = make_cases(before, window, {10, 11, 12})
    assert cases[0].history == [(10, 2)]
    assert cases[0].truth == {11, 12} and cases[0].group == "sparse"
    assert cases[1].group == "cold" and cases[1].history == []
    assert all(99 not in c.truth for c in cases)


def test_training_snapshot_resists_future_changes():
    m = read_movies(FIXTURE)
    r = pd.concat(rating_chunks(FIXTURE, m.movieId, 32))
    movies = [
        dict(id=x.movieId, title=x.title, genres=x.genres.split("|"))
        for x in m.itertuples()
    ]
    r = r.rename(
        columns={"userId": "user_id", "movieId": "movie_id", "timestamp": "ts"}
    ).sort_values("ts")
    train, _, test = split(r)
    first, _ = fit_snapshot(movies, train, 1, 42)
    contaminated = r.copy()
    contaminated.loc[contaminated.ts >= test.ts.min(), ["rating", "movie_id"]] = [5, 99]
    second, _ = fit_snapshot(movies, split(contaminated)[0], 1, 42)
    assert 99 not in first.items and first.items == second.items
    assert first.counts.sum() == (train.rating >= 4).sum()
    np.testing.assert_array_equal(first.counts, second.counts)
    np.testing.assert_allclose(first.v["item"], second.v["item"])


def test_round_robin_dedup_and_depth():
    assert merge_candidates([[1, 2, 3], [1, 4], [2, 5]], 4) == [1, 2, 4, 5]
    assert merge_candidates([[], [8], []]) == [8]


def test_metric_denominators_include_missed_targets():
    recall100, recall10, ndcg = metrics([4, 2, 1], [4, 2, 1], {1, 2, 3})
    assert recall100 == recall10 == 2 / 3
    assert 0 < ndcg < 2 / 3
