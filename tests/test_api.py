from uuid import uuid4
import pytest
from fastapi.testclient import TestClient
from sqlalchemy import text
from cinerank.api import app
from cinerank.data import ingest
from cinerank.db import engine, migrate
from cinerank.train import run
from conftest import FIXTURE

pytestmark = pytest.mark.usefixtures("database")
client = TestClient(app)


@pytest.fixture(autouse=True)
def fresh_pointer(database, monkeypatch, tmp_path):
    monkeypatch.setenv("ARTIFACT_DIR", str(tmp_path / "artifacts"))


def test_repeatable_migration_and_import():
    with engine().connect() as c:
        expected = c.scalar(text("SELECT count(*) FROM interactions"))
    migrate()
    ingest(FIXTURE, "fixture")
    with engine().connect() as c:
        assert c.scalar(text("SELECT count(*) FROM interactions")) == expected
        assert c.scalar(text("SELECT count(*) FROM schema_migrations")) == 1


def test_absent_model_works_from_postgres():
    assert client.get("/health").json()["model"] == "fallback"
    assert client.get("/recommendations/1").json()["strategy"] == "content_fallback"
    assert (
        client.get("/recommendations/1000").json()["strategy"] == "popularity_fallback"
    )


def test_new_user_and_zero_interaction_movie():
    result = client.get("/recommendations/9000?genres=Sci-Fi&limit=3").json()
    assert result["strategy"] == "genre_onboarding_fallback"
    assert all("Sci-Fi" in m["genres"] for m in result["items"])
    sim = client.get("/items/99/similar?limit=4").json()
    assert sim["strategy"] == "metadata_similarity"
    assert len(sim["items"]) == 4 and all(x["id"] != 99 for x in sim["items"])
    assert "Sci-Fi" in sim["items"][0]["genres"]


def test_checkpointed_model_serves_and_excludes_all_seen(tmp_path):
    result = run(
        "fixture", 2, [[0.3, 0.2, 0.4, 0.1]], output=tmp_path / "benchmark.json"
    )
    assert result["version"] == client.get("/health").json()["version"]
    res = client.get("/recommendations/1?limit=100").json()
    assert res["strategy"] == "hybrid"
    ids = [x["id"] for x in res["items"]]
    with engine().connect() as c:
        seen = set(c.scalars(text("SELECT movie_id FROM interactions WHERE user_id=1")))
    assert ids and not seen.intersection(ids) and len(set(ids)) == len(ids)
    assert client.get("/recommendations/8432").json()["strategy"] == "popularity"
    assert (
        client.get("/recommendations/8432?genres=Drama").json()["strategy"]
        == "genre_onboarding"
    )
    assert client.get("/evaluation").json()["selected"] == res["ranker"]
    # Add a catalog item after publishing the checkpoint, with no rating rows.
    with engine().begin() as c:
        c.execute(
            text("""INSERT INTO movies (id,title,genres,metadata_vec)
            SELECT 1001,'New Orbit',genres,metadata_vec FROM movies WHERE id=99""")
        )
    refreshed = client.get("/recommendations/8432?genres=Sci-Fi&limit=100").json()
    assert refreshed["version"] == result["version"]
    assert refreshed["catalog_size"] == res["catalog_size"] + 1
    assert 1001 in {m["id"] for m in refreshed["items"]}
    assert client.get("/items/1001/similar").json()["items"]


def test_interaction_is_saved_retriable_and_immediately_excluded():
    uid = 8001
    first = client.get(f"/recommendations/{uid}").json()
    movie = first["items"][0]["id"]
    body = dict(user_id=uid, movie_id=movie, rating=2.5, request_id=str(uuid4()))
    created = client.post("/interactions", json=body)
    assert created.status_code == 201
    replay = client.post("/interactions", json=body)
    assert replay.status_code == 200 and replay.json()["id"] == created.json()["id"]
    assert client.post("/interactions", json={**body, "rating": 4}).status_code == 409
    fresh = client.get(f"/recommendations/{uid}?limit=100").json()
    assert movie not in {x["id"] for x in fresh["items"]}
    assert client.get(f"/users/{uid}/history").json()["items"][0]["rating"] == 2.5


@pytest.mark.parametrize(
    "endpoint",
    [
        "/recommendations/0",
        "/recommendations/1?limit=0",
        "/recommendations/1?limit=101",
        "/recommendations/1?genres=Unknown",
        "/items/1/similar?limit=101",
    ],
)
def test_invalid_queries(endpoint):
    assert client.get(endpoint).status_code == 422


def test_bad_interactions_and_unknown_item():
    body = dict(user_id=8, movie_id=1, rating=3.2, request_id=str(uuid4()))
    assert client.post("/interactions", json=body).status_code == 422
    assert (
        client.post(
            "/interactions", json={**body, "rating": 4, "movie_id": 834123}
        ).status_code
        == 404
    )
    assert client.get("/items/834123/similar").status_code == 404


def test_corrupt_artifact_downgrades_cleanly(monkeypatch, tmp_path):
    monkeypatch.setenv("ARTIFACT_DIR", str(tmp_path))
    v = str(uuid4())
    (tmp_path / "CURRENT").write_text(v)
    (tmp_path / v).mkdir()
    (tmp_path / v / "manifest.json").write_text("invalid")
    assert client.get("/health").json()["model"] == "fallback"
    assert client.get("/recommendations/1").json()["items"]


def test_duplicate_across_import_batches_rolls_back(tmp_path):
    import shutil
    from psycopg.errors import UniqueViolation

    shutil.copy(FIXTURE / "movies.csv", tmp_path / "movies.csv")
    (tmp_path / "ratings.csv").write_text(
        "userId,movieId,rating,timestamp\n5566,1,4,101\n5566,2,4,102\n5566,1,5,101\n"
    )
    with pytest.raises(UniqueViolation):
        ingest(tmp_path, "invalid", chunk_size=1)
    with engine().connect() as c:
        assert not c.scalar(
            text("SELECT count(*) FROM interactions WHERE source='invalid'")
        )
        assert not c.scalar(text("SELECT count(*) FROM users WHERE id=5566"))
