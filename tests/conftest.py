import os
import uuid
from pathlib import Path
import pytest
from sqlalchemy import create_engine
from sqlalchemy.engine import make_url
from cinerank.data import ingest
from cinerank.db import engine

FIXTURE = Path(__file__).parent / "fixture"


@pytest.fixture(scope="module")
def database(tmp_path_factory):
    """Only the unique schema created for this test module is dropped."""
    url = make_url(
        os.getenv(
            "TEST_DATABASE_URL",
            os.getenv(
                "DATABASE_URL", str(engine().url.render_as_string(hide_password=False))
            ),
        )
    )
    admin = create_engine(url)
    schema = "cinerank_test_" + uuid.uuid4().hex
    with admin.begin() as conn:
        conn.exec_driver_sql("CREATE EXTENSION IF NOT EXISTS vector WITH SCHEMA public")
        conn.exec_driver_sql(f"CREATE SCHEMA {schema}")
    with pytest.MonkeyPatch.context() as patch:
        patch.setenv(
            "DATABASE_URL",
            url.update_query_dict(
                {"options": f"-csearch_path={schema},public"}
            ).render_as_string(hide_password=False),
        )
        patch.setenv("ARTIFACT_DIR", str(tmp_path_factory.mktemp("models")))
        patch.setenv(
            "MLFLOW_TRACKING_URI", tmp_path_factory.mktemp("tracking").as_uri()
        )
        engine.cache_clear()
        try:
            ingest(FIXTURE, "fixture")
            yield
        finally:
            engine().dispose()
            engine.cache_clear()
            with admin.begin() as conn:
                conn.exec_driver_sql(f"DROP SCHEMA {schema} CASCADE")
            admin.dispose()
