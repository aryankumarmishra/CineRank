import hashlib
import shutil
import tempfile
import urllib.request
import zipfile
from pathlib import Path
import numpy as np
import pandas as pd
from .content import encode
from .db import engine, migrate

URL = "https://files.grouplens.org/datasets/movielens/ml-latest-small.zip"
SHA256 = "696d65a3dfceac7c45750ad32df2c259311949efec81f0f144fdfb91ebc9e436"


def download(root):
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=root) as tmp:
        target = Path(tmp) / "download.zip"
        with (
            urllib.request.urlopen(URL, timeout=90) as response,
            target.open("wb") as out,
        ):
            shutil.copyfileobj(response, out)
        with target.open("rb") as archive:
            checksum = hashlib.file_digest(archive, "sha256").hexdigest()
        if checksum != SHA256:
            raise ValueError(
                "Dataset checksum changed. Review the new release and terms first."
            )
        with zipfile.ZipFile(target) as z:
            for name in ("movies.csv", "ratings.csv", "README.txt"):
                dest = root / "ml-latest-small" / name
                dest.parent.mkdir(exist_ok=True)
                scratch = Path(tmp) / name
                with (
                    z.open("ml-latest-small/" + name) as src,
                    scratch.open("wb") as out,
                ):
                    shutil.copyfileobj(src, out)
                scratch.replace(dest)
    return root / "ml-latest-small"


def integer_column(values, minimum):
    return (
        np.isfinite(values).all()
        and (values == values.astype("int64")).all()
        and (values >= minimum).all()
    )


def read_movies(folder):
    movies = pd.read_csv(
        Path(folder) / "movies.csv",
        usecols=["movieId", "title", "genres"],
        keep_default_na=False,
    )
    if (
        movies.empty
        or not integer_column(movies.movieId, 1)
        or movies.movieId.duplicated().any()
        or not movies.title.str.strip().all()
    ):
        raise ValueError("Expected unique positive movie IDs and nonempty titles")
    return movies


RATING_FIELDS = ["userId", "movieId", "rating", "timestamp"]


def rating_chunks(folder, movie_ids, chunk_size):
    with pd.read_csv(
        Path(folder) / "ratings.csv", usecols=RATING_FIELDS, chunksize=chunk_size
    ) as reader:
        for frame in reader:
            if frame.empty or frame.isna().any().any():
                raise ValueError("Missing rating records")
            if (
                not integer_column(frame.userId, 1)
                or not integer_column(frame.movieId, 1)
                or not integer_column(frame.timestamp, 0)
            ):
                raise ValueError("Invalid user, movie or timestamp")
            if (
                not frame.movieId.isin(movie_ids).all()
                or not frame.rating.isin(np.arange(0.5, 5.1, 0.5)).all()
            ):
                raise ValueError("Unknown movie or invalid rating")
            yield frame[RATING_FIELDS]


def ingest(folder, source="movielens", chunk_size=100000):
    movies = read_movies(folder)
    records = [
        dict(id=int(m.movieId), title=m.title, genres=m.genres.split("|"))
        for m in movies.itertuples()
    ]
    migrate()
    with engine().begin() as sa:
        conn = sa.connection.driver_connection
        with conn.cursor() as cur:
            cur.execute("SELECT pg_advisory_xact_lock(784024)")
            cur.execute("CREATE TEMP TABLE movie_load (LIKE movies) ON COMMIT DROP")
            with cur.copy(
                "COPY movie_load (id,title,genres,metadata_vec) FROM STDIN"
            ) as copy:
                for offset in range(0, len(records), 1024):
                    batch = records[offset : offset + 1024]
                    for m, vec in zip(batch, encode(batch)):
                        copy.write_row(
                            (m["id"], m["title"], m["genres"], str(vec.tolist()))
                        )
            cur.execute("""INSERT INTO movies SELECT * FROM movie_load ON CONFLICT (id) DO UPDATE
                SET title=excluded.title, genres=excluded.genres, metadata_vec=excluded.metadata_vec
                WHERE (movies.title,movies.genres) IS DISTINCT FROM (excluded.title,excluded.genres)""")
            cur.execute(
                "CREATE TEMP TABLE rating_load (user_id integer, movie_id integer, rating numeric, ts bigint, UNIQUE(user_id,movie_id,ts)) ON COMMIT DROP"
            )
            with cur.copy("COPY rating_load FROM STDIN") as copy:
                for frame in rating_chunks(folder, movies.movieId, chunk_size):
                    for row in frame.itertuples(index=False, name=None):
                        copy.write_row(row)
            cur.execute("SELECT count(*), count(DISTINCT user_id) FROM rating_load")
            n_ratings, n_users = cur.fetchone()
            cur.execute(
                "INSERT INTO users SELECT DISTINCT user_id FROM rating_load ON CONFLICT DO NOTHING"
            )
            cur.execute(
                """INSERT INTO interactions (user_id,movie_id,rating,ts,source,event_key)
                SELECT user_id,movie_id,rating,ts,%s,concat_ws('/',user_id,movie_id,ts) FROM rating_load
                ON CONFLICT (source,event_key) DO UPDATE SET rating=excluded.rating WHERE interactions.rating<>excluded.rating""",
                (source,),
            )
    return {
        "movies": len(records),
        "ratings": n_ratings,
        "users": n_users,
    }
