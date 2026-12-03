import json
import os
import platform
import uuid
from pathlib import Path
import faiss
import mlflow
import numpy as np
import pandas as pd
import torch
from sqlalchemy import text
from . import artifacts
from .db import engine, catalog
from .engine import fit_snapshot
from .evaluate import split, cutoff, make_cases, evaluate, ranking_examples, METHODS
from .network import train_ranker


def run(
    source, epochs, weights_grid, semantic_model=None, output="reports/benchmark.json"
):
    torch.set_num_threads(1)
    faiss.omp_set_num_threads(1)
    with engine().connect() as c:
        movies = catalog(c)
        ratings = pd.read_sql(
            text(
                "SELECT user_id,movie_id,rating::real,ts FROM interactions WHERE source=:s ORDER BY ts,user_id,movie_id"
            ),
            c,
            params={"s": source},
        )
    train, val, test = split(ratings)
    inner_cut = cutoff(train, 0.80)
    early = train[train.ts < inner_cut]
    late = train[train.ts >= inner_cut]
    inner, _ = fit_snapshot(movies, early, epochs, 42, semantic_model)
    examples = make_cases(early, late, inner.items, training=True)
    x, y = ranking_examples(inner, examples)
    ranker = train_ranker(x, y, 42)
    del inner
    print(
        f"Fitted ranker on {len(y)} candidate judgments from the training window",
        flush=True,
    )
    model, checkpoints = fit_snapshot(
        movies, train, epochs, 42, semantic_model, include_ncf=True
    )
    model.ranker = ranker
    valid_cases = make_cases(train, val, model.items)
    if not valid_cases:
        raise ValueError("Need eligible validation cases")
    tried = []
    for w in weights_grid:
        w = np.asarray(w, dtype="float32")
        if w.shape != (4,) or not np.isfinite(w).all() or np.any(w < 0) or w.sum() <= 0:
            raise ValueError(
                "Specify four finite nonnegative weights with a positive sum"
            )
        w = w / w.sum()
        score = evaluate(model, valid_cases, ["weighted"], w)["all"]["weighted"][
            "ndcg_10"
        ]
        tried.append(dict(weights=w.tolist(), ndcg_10=score))
    best = max(tried, key=lambda entry: entry["ndcg_10"])
    weights = np.asarray(best["weights"])
    validation = evaluate(model, valid_cases, METHODS, weights)
    selected = (
        "learned"
        if validation["all"]["learned"]["ndcg_10"] > best["ndcg_10"]
        else "weighted"
    )
    # Final choices are fixed above. The test responses only measure them.
    test_cases = make_cases(pd.concat([train, val]), test, model.items)
    results = evaluate(model, test_cases, METHODS, weights)
    version = str(uuid.uuid4())
    config = dict(
        version=version,
        source=source,
        epochs=epochs,
        seed=42,
        weights=best["weights"],
        selected=selected,
        cutoff=int(val.ts.min()),
        semantic_model=semantic_model,
    )
    report = dict(
        **config,
        train_events=len(train),
        validation_events=len(val),
        test_events=len(test),
        ranker_cutoff=inner_cut,
        ranker_examples=len(y),
        ranker_positives=int(sum(y)),
        validation_start=int(val.ts.min()),
        test_start=int(test.ts.min()),
        eligible_movies=len(model.movies),
        total_movies=len(movies),
        total_users=int(ratings.user_id.nunique()),
        input_events=len(ratings),
        validation_grid=tried,
        validation=validation,
        test=results,
        environment=dict(
            python=platform.python_version(),
            torch=torch.__version__,
            faiss=faiss.__version__,
            cpu_threads=1,
        ),
    )
    directory = artifacts.save(version, model, checkpoints, config)
    (directory / "evaluation.json").write_text(json.dumps(report, indent=2))
    mlflow.set_tracking_uri(
        os.getenv("MLFLOW_TRACKING_URI", Path("state/mlruns").resolve().as_uri())
    )
    mlflow.set_experiment("CineRank")
    with mlflow.start_run(run_name=version) as tracking:
        mlflow.log_params({k: v for k, v in config.items() if v is not None})
        mlflow.log_metrics(
            {"test_" + k: v for k, v in results["all"][selected].items()}
        )
        mlflow.log_artifact(str(directory / "evaluation.json"))
        report["mlflow_run"] = tracking.info.run_id
    with engine().begin() as c:
        c.execute(
            text("""INSERT INTO model_runs(version,cutoff,selection,metadata)
                  VALUES (:v,:t,:s,CAST(:m AS jsonb))"""),
            dict(v=version, t=config["cutoff"], s=selected, m=json.dumps(report)),
        )
    artifacts.promote(version)
    target = Path(output)
    target.parent.mkdir(parents=True, exist_ok=True)
    temp = target.with_suffix(f".{version}.tmp")
    temp.write_text(json.dumps(report, indent=2) + "\n")
    temp.replace(target)
    return {
        "version": version,
        "default": selected,
        "test": results["all"][selected],
        "report": str(target),
    }
