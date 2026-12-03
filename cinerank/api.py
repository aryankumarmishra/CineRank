import hashlib
import json
import os
import time
from typing import Annotated
from uuid import UUID
from fastapi import FastAPI, HTTPException, Query, Path as ApiPath
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field, ConfigDict
import redis
from sqlalchemy import text
from sqlalchemy.exc import SQLAlchemyError
from .content import GENRES
from .db import engine, history
from .service import get_snapshot, recommend

app = FastAPI(
    title="CineRank",
    version="1.0.0",
    description="A local, two-stage movie discovery engine",
)
Id = Annotated[int, ApiPath(gt=0, le=2147483647)]
Limit = Annotated[int, Query(ge=1, le=100)]
cache = (
    redis.Redis.from_url(
        os.environ["REDIS_URL"], socket_connect_timeout=0.12, socket_timeout=0.12
    )
    if os.getenv("REDIS_URL")
    else None
)


class Rating(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)
    user_id: int = Field(gt=0, le=2147483647)
    movie_id: int = Field(gt=0, le=2147483647)
    rating: float = Field(ge=0.5, le=5, multiple_of=0.5)
    request_id: UUID


@app.exception_handler(SQLAlchemyError)
async def unavailable(request, exc):
    return JSONResponse(
        status_code=503,
        content={"detail": "PostgreSQL is unavailable or needs migration."},
    )


@app.get("/health")
def health():
    with engine().connect() as c:
        e, cfg, _ = get_snapshot(c)
    return dict(
        status="ok" if e else "empty_catalog",
        database="ready",
        model="ready" if cfg["version"] else "fallback",
        version=cfg["version"],
    )


@app.get("/recommendations/{user_id}")
def recommendations(
    user_id: Id,
    limit: Limit = 12,
    genres: Annotated[list[str] | None, Query(max_length=19)] = None,
):
    prefs = list(dict.fromkeys(genres or []))
    if not set(prefs) <= set(GENRES):
        raise HTTPException(422, "Unknown genre. Use the names returned by /demo.")
    with engine().connect() as c:
        model, cfg, rev = get_snapshot(c)
        hist = history(c, user_id)
    key = None
    if cache:
        fingerprint = hashlib.sha256(
            repr((cfg["version"], rev, user_id, hist, prefs, limit)).encode()
        ).hexdigest()
        key = "cinerank:v1:" + fingerprint
        try:
            hit = cache.get(key)
            if hit:
                return json.loads(hit)
        except redis.RedisError:
            pass
    result = recommend(model, cfg, user_id, hist, prefs, limit)
    if key:
        try:
            cache.setex(key, 120, json.dumps(result))
        except redis.RedisError:
            pass
    return result


@app.get("/items/{item_id}/similar")
def similar(item_id: Id, limit: Limit = 8):
    with engine().connect() as c:
        item = (
            c.execute(
                text("SELECT title,genres FROM movies WHERE id=:id"), {"id": item_id}
            )
            .mappings()
            .first()
        )
        if not item:
            raise HTTPException(404, "Movie not found")
        c.exec_driver_sql("SET LOCAL hnsw.ef_search = 120")
        rows = (
            c.execute(
                text("""SELECT id,title,genres,1-(metadata_vec <=> (SELECT metadata_vec FROM movies WHERE id=:id)) AS similarity
            FROM movies WHERE id<>:id ORDER BY metadata_vec <=> (SELECT metadata_vec FROM movies WHERE id=:id) LIMIT :k"""),
                {"id": item_id, "k": limit},
            )
            .mappings()
            .all()
        )
    return dict(
        item_id=item_id,
        strategy="metadata_similarity",
        items=[
            dict(r, rank=n, reason="Similar title or genres.")
            for n, r in enumerate(rows, 1)
        ],
    )


@app.post("/interactions", status_code=201)
def record(body: Rating):
    with engine().begin() as c:
        if not c.scalar(text("SELECT 1 FROM movies WHERE id=:m"), {"m": body.movie_id}):
            raise HTTPException(404, "Movie not found")
        p = dict(
            u=body.user_id,
            m=body.movie_id,
            r=body.rating,
            t=int(time.time()),
            k=str(body.request_id),
        )
        c.execute(text("INSERT INTO users VALUES (:u) ON CONFLICT DO NOTHING"), p)
        event = c.execute(
            text("""INSERT INTO interactions(user_id,movie_id,rating,ts,source,event_key)
            VALUES (:u,:m,:r,:t,'api',:k) ON CONFLICT(source,event_key) DO NOTHING RETURNING id"""),
            p,
        ).scalar()
        if event is None:
            old = c.execute(
                text(
                    "SELECT id,user_id,movie_id,rating FROM interactions WHERE source='api' AND event_key=:k"
                ),
                p,
            ).one()
            if (old.user_id, old.movie_id, float(old.rating)) != (
                body.user_id,
                body.movie_id,
                body.rating,
            ):
                raise HTTPException(
                    409, "Request ID was already used for a different rating"
                )
            return JSONResponse(
                status_code=200, content=dict(id=old.id, saved=True, replayed=True)
            )
    return dict(id=event, saved=True, replayed=False)


@app.get("/demo")
def demo():
    with engine().connect() as c:
        profiles = (
            c.execute(
                text("""SELECT user_id AS id,count(DISTINCT movie_id) AS ratings FROM interactions
            WHERE source<>'api' GROUP BY user_id ORDER BY user_id LIMIT 8""")
            )
            .mappings()
            .all()
        )
        model, cfg, _ = get_snapshot(c)
    return dict(
        users=[dict(r) for r in profiles],
        genres=GENRES,
        version=cfg["version"],
        ranker=cfg["selected"],
        catalog_size=len(model.movies) if model else 0,
    )


@app.get("/users/{user_id}/history")
def recent(user_id: Id, limit: Limit = 50):
    with engine().connect() as c:
        rows = (
            c.execute(
                text("""SELECT m.id,m.title,m.genres,i.rating::real,i.ts,i.source FROM interactions i
             JOIN movies m ON m.id=i.movie_id WHERE i.user_id=:u ORDER BY i.ts DESC,i.id DESC LIMIT :k"""),
                {"u": user_id, "k": limit},
            )
            .mappings()
            .all()
        )
    return dict(user_id=user_id, items=[dict(r) for r in rows])


@app.get("/evaluation")
def evaluation():
    with engine().connect() as c:
        _, cfg, _ = get_snapshot(c)
        report = c.scalar(
            text("SELECT metadata FROM model_runs WHERE version=:v"),
            {"v": cfg["version"]},
        )
    if not report:
        raise HTTPException(404, "Train a model to view its evaluation")
    return report
