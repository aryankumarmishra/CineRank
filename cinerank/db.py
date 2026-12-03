import os
from pathlib import Path
from functools import lru_cache
from sqlalchemy import create_engine, text

ROOT = Path(__file__).resolve().parent.parent


@lru_cache
def engine():
    url = os.getenv(
        "DATABASE_URL",
        "postgresql+psycopg://cinerank:localdemo@127.0.0.1:55432/cinerank",
    )
    return create_engine(url, pool_pre_ping=True)


def migrate():
    with engine().begin() as conn:
        conn.execute(text("SELECT pg_advisory_xact_lock(784023)"))
        conn.exec_driver_sql(
            "CREATE TABLE IF NOT EXISTS schema_migrations (version text PRIMARY KEY)"
        )
        for path in sorted((ROOT / "migrations").glob("*.sql")):
            if not conn.scalar(
                text("SELECT 1 FROM schema_migrations WHERE version=:v"),
                {"v": path.name},
            ):
                conn.exec_driver_sql(path.read_text())
                conn.execute(
                    text("INSERT INTO schema_migrations VALUES (:v)"), {"v": path.name}
                )


def catalog(conn):
    return [
        dict(row)
        for row in conn.execute(
            text("SELECT id,title,genres FROM movies ORDER BY id")
        ).mappings()
    ]


def history(conn, user):
    return list(
        conn.execute(
            text(
                "SELECT movie_id, rating FROM interactions WHERE user_id=:u ORDER BY ts,id"
            ),
            {"u": user},
        ).tuples()
    )
