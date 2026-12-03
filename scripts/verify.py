"""Exercise a running local instance and measure warm recommendation HTTP latency."""

import argparse
import json
import os
import platform
import time
import uuid
from pathlib import Path
import httpx
import numpy as np
from sqlalchemy import create_engine, text

parser = argparse.ArgumentParser()
parser.add_argument("--url", default="http://127.0.0.1:8100")
parser.add_argument("--requests", type=int, default=120)
parser.add_argument("--out", default="reports/verification.json")
args = parser.parse_args()
if args.requests < 1:
    parser.error("--requests must be positive")
sql = create_engine(
    os.getenv(
        "DATABASE_URL",
        "postgresql+psycopg://cinerank:localdemo@127.0.0.1:55432/cinerank",
    )
)
with httpx.Client(base_url=args.url, timeout=30, trust_env=False) as client:

    def get(path):
        response = client.get(path)
        response.raise_for_status()
        return response.json()

    health = get("/health")
    assert health["model"] == "ready"
    demo = get("/demo")
    existing = demo["users"][0]["id"]
    guest = 1_000_000 + uuid.uuid4().int % 1_000_000_000
    warm = get(f"/recommendations/{existing}?limit=10")
    cold = get(f"/recommendations/{guest}?limit=10")
    onboard = get(f"/recommendations/{guest}?genres=Sci-Fi&limit=10")
    assert (
        warm["strategy"] == "hybrid"
        and cold["strategy"] == "popularity"
        and onboard["strategy"] == "genre_onboarding"
    )
    with sql.connect() as conn:
        seen = set(
            conn.scalars(
                text("SELECT movie_id FROM interactions WHERE user_id=:u"),
                {"u": existing},
            )
        )
    assert not seen.intersection(m["id"] for m in warm["items"])
    film = onboard["items"][0]
    assert "Sci-Fi" in film["genres"] and get(f"/items/{film['id']}/similar")["items"]
    key = str(uuid.uuid4())
    response = client.post(
        "/interactions",
        json=dict(user_id=guest, movie_id=film["id"], rating=4.5, request_id=key),
    )
    assert response.status_code == 201
    with sql.connect() as conn:
        saved = conn.execute(
            text(
                "SELECT user_id,movie_id,rating FROM interactions WHERE source='api' AND event_key=:k"
            ),
            {"k": key},
        ).one()
        dbversion = conn.scalar(text("SHOW server_version"))
    assert (saved.user_id, saved.movie_id, float(saved.rating)) == (
        guest,
        film["id"],
        4.5,
    )
    after = get(f"/recommendations/{guest}?limit=100")
    assert (
        film["id"] not in [m["id"] for m in after["items"]]
        and after["version"] == health["version"]
    )
    uids = [x["id"] for x in demo["users"]]
    for uid in uids:
        get(f"/recommendations/{uid}?limit=10")
    times = []
    for i in range(args.requests):
        start = time.perf_counter_ns()
        get(f"/recommendations/{uids[i % len(uids)]}?limit=10")
        times.append((time.perf_counter_ns() - start) / 1e6)
    report = dict(
        health=health,
        existing=dict(
            user_id=existing,
            strategy=warm["strategy"],
            results=len(warm["items"]),
            seen_overlap=0,
        ),
        cold=dict(
            user_id=guest,
            unseeded=cold["strategy"],
            seeded=onboard["strategy"],
            first_genre=film["genres"],
        ),
        saved=dict(
            id=response.json()["id"],
            movie_id=film["id"],
            rating=float(saved.rating),
            verified_in_postgres=True,
            excluded_after_write=True,
        ),
        latency=dict(
            requests=len(times),
            warmups=len(uids),
            users=uids,
            concurrency=1,
            limit=10,
            unit="ms",
            mean=np.mean(times),
            p50=np.percentile(times, 50),
            p95=np.percentile(times, 95),
            p99=np.percentile(times, 99),
            max=max(times),
        ),
        setup=dict(
            url=args.url,
            postgres=dbversion,
            system=platform.platform(),
            processor=platform.machine(),
            python=platform.python_version(),
            cpu_quota=Path("/sys/fs/cgroup/cpu.max").read_text().strip()
            if Path("/sys/fs/cgroup/cpu.max").exists()
            else None,
            cache="enabled" if os.getenv("REDIS_URL") else "disabled",
            client="httpx keep-alive, serial, parsing JSON included",
        ),
    )
    Path(args.out).write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))
