# CineRank

CineRank is a local movie recommendation engine with a Next.js screening room and a FastAPI service. It retrieves unseen films from three sources and selects its ranker on a chronological validation set. The default run uses CPU inference and keyless dependencies.

**Measured result.** Across 227 MovieLens test cases, the weighted hybrid achieved **0.3652 candidate Recall@100, 0.1372 Recall@10, and 0.1952 NDCG@10**. The learned ranker achieved 0.1951 NDCG@10. Item-neighbor CF led on NDCG@10 at 0.1985. [Full benchmark and verification](reports/RESULTS.md)

## Run the MovieLens demo

Use Docker Engine with Compose v2 on Linux/amd64 or Docker Desktop with Linux/amd64 containers. The initial build downloads CPU PyTorch, JavaScript dependencies and container images. Review the GroupLens terms before downloading. Latest Small is a research dataset. Commercial or revenue-bearing use requires prior permission from GroupLens. [Dataset terms](https://files.grouplens.org/datasets/movielens/ml-latest-small-README.html)

```sh
./scripts/demo.sh --accept-terms
```

Open **http://localhost:3000** for the screening room and **http://localhost:8100/docs** for the API. The script builds both images, waits for PostgreSQL, checks the download, imports the data, trains and evaluates on CPU, and starts the app. Repeated imports preserve row counts. Each training run creates a new version.

Equivalent individual commands follow.

```sh
docker compose build
docker compose up -d --wait db
docker compose run --rm api python -m cinerank download --accept-terms
docker compose run --rm api python -m cinerank import data/ml-latest-small
docker compose run --rm api python -m cinerank train
docker compose up -d api web
docker compose exec api python -m pytest -q
docker compose exec api python scripts/verify.py
```

The verification command creates a fresh demo viewer, saves one rating, checks its SQL row and measures the running API. Raw results go to `reports/verification.json`. Stop services with `docker compose down`. Database and model state persist in named volumes. Published Compose ports bind to loopback.

### Native app with the Compose database

The recorded run used this route. Start in the repository root with Python 3.12 and Node 22 or 24.

```sh
docker compose up -d --wait db
python3.12 -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements.txt
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python -m cinerank download --accept-terms
python -m cinerank import data/ml-latest-small
python -m cinerank train
python -m pytest -q
uvicorn cinerank.api:app --host 127.0.0.1 --port 8100
```

In a second terminal run the frontend.

```sh
cd web
npm ci
npm run dev
```

### Offline fixture and larger catalogs

Tests require installed dependencies and local PostgreSQL with pgvector. They create and remove their own randomly named test schema. `TEST_DATABASE_URL` overrides the test server. The synthetic CSVs contain invented films, rating histories and a movie with zero interactions. They exercise code paths independently of the MovieLens download.

For a fixture-only demo, use a fresh database and artifact directory. Run `python -m cinerank import tests/fixture --source fixture`, then `python -m cinerank train --source fixture`. Use separate databases for catalogs with overlapping IDs.

For a larger release in the MovieLens CSV format, point the importer at its directory. For example, use `python -m cinerank import data/ml-25m --source ml25m --chunk-size 50000`, followed by `python -m cinerank train --source ml25m`. Ingestion streams rating chunks through PostgreSQL COPY in one transaction. Training holds the selected ratings in memory. The measured scale is Latest Small.

## Two-minute demo

1. Open **Discover** with Viewer 001. The strategy strip identifies hybrid retrieval and its candidate count. Open a film to inspect the reason, retrieval sources and metadata neighbors.
2. Use the viewer menu to **Start as a new viewer**. Apply empty preferences to see popularity. Choose **Sci-Fi** under **Tune preferences** to see genre onboarding.
3. Open a recommendation, select a rating and choose **Save rating**. The film leaves discovery and **History** shows the rating. A rating of 4 or more also contributes to the viewer's positive preference profile.
4. Open **Model lab**. Switch between validation and test, then inspect the sparse and cold cohorts. Compare both rankers and seven other methods.

The illustrations were created for this demo. Shared genres, collaborative retrieval and observed popularity supply the descriptive reasons on the cards. [Artwork credits](web/public/art/PROVENANCE.md)

## Architecture

```mermaid
flowchart LR
  CSV["MovieLens CSVs"] --> I["Validate and COPY"] --> DB[("PostgreSQL + pgvector")]
  DB --> T["Time split and CPU training"] --> V["Validation selection"]
  V --> A["Versioned vectors and PyTorch checkpoints"]
  V --> L["MLflow runs and SQL metadata"]
  A --> C["FAISS retrieval + popularity"]
  DB --> H["Live history and genre profile"] --> C
  C --> D["Exclude seen films and merge top 100"] --> R["Weighted or learned ranker"]
  R --> API["FastAPI"] --> W["Next.js screening room"]
  DB --> |Metadata neighbors| API
  W --> |Rating with request UUID| DBW["API write transaction"] --> DB
  API -.-> K[("Optional Redis cache")]
```

| Component | Implementation |
| --- | --- |
| Data validation, import, schema and indexes | `cinerank/data.py`, `migrations/` |
| Factorization, two towers, interaction MLP and ranker | `cinerank/network.py` |
| Candidates, cold paths and collaborative baselines | `cinerank/engine.py` |
| Chronological cases and ranking metrics | `cinerank/evaluate.py` |
| Training, selection, MLflow and artifacts | `cinerank/train.py`, `cinerank/artifacts.py` |
| API, live history, fallback and caching | `cinerank/api.py`, `cinerank/service.py` |
| Discovery, history and evaluation UI | `web/app/` |

### Data and scoring

- **Positive interaction.** Ratings of 4.0–5.0 are positive on MovieLens's 0.5–5.0 scale. All ratings exclude the movie from future discovery. The latest rating for a viewer/movie pair determines its current preference value. Negative sampling excludes every movie the viewer rated in the training window.
- **Popularity and content.** Positive viewer counts determine global popularity. Hashed title unigrams/bigrams and normalized genre indicators form a cosine-searchable vector. The content query averages vectors for liked films. A newly imported film is eligible for metadata retrieval even with zero ratings.
- **Collaborative methods.** User-neighbor CF aggregates votes from up to 40 similar training viewers. Item-neighbor CF sums cosine similarity to liked items through a sparse matrix. A normalized matrix-factorization model and a separate two-tower model learn 32-dimensional vectors with pairwise logistic loss. Neural CF trains an interaction MLP on pretrained factorization vectors and their elementwise product. Its exhaustive scoring is an offline comparator.
- **Candidate retrieval.** FAISS HNSW indexes hold item-tower and content vectors. Retrieval overfetches to cover seen movies and interleaves the two lists with popularity, deduplicating up to 100 films. Learned user vectors blend with the mean of liked item vectors. Viewers absent from the checkpoint can obtain a collaborative query from liked items with trained factors.
- **Ranking.** Four features capture collaborative cosine, content cosine, log-normalized training popularity and genre affinity. A 4→16→1 PyTorch MLP competes with a weighted sum. Validation selected weights of 0.15, 0.06, 0.76 and 0.03 respectively. Repeat `--weights` with four comma-separated values to specify a different validation grid.
- **Cold start.** Explicit genres rank by genre overlap with a popularity tie-breaker. Without usable preferences the API returns popularity. Unrated films use metadata similarity. New ratings affect the next request while the checkpoint stays fixed.

### Evaluation protocol

Global 70/15/15 event quantiles define disjoint chronological windows, keeping tied timestamps together. The run used 70,585 training, 15,125 validation and 15,126 test interactions. All methods share 7,056 eligible movies with at least one observed training rating. This conservative availability assumption excludes later catalog additions from offline scoring. Online discovery can use all 9,742 imported metadata records.

An inner 80/20 chronological split of training supplies ranker examples. Their retrieval model and popularity come from the earlier portion. The later training portion supplies positive labels and sampled unobserved candidates from the actual retrieval pool. The ranker received 9,408 examples, including 1,049 positives. The final retriever fits the full training window. Validation selects the weighted parameters and the default ranker by macro NDCG@10. All weights and popularity counts are frozen before scoring test cases.

At recommendation time, the viewer profile can read strictly earlier ratings, including earlier validation or test activity in sequential replay. Profile updates occur after each entire timestamp batch. For each viewer and cohort, take the first timestamp with a relevant target. Targets are distinct, eligible, unseen positives in the next 20 rating events in that window, extending through ties at the final timestamp. A viewer may contribute one case per cohort. This measures retrieval of near-future likes conditional on an eligible positive.

**Established** means five or more distinct previously rated films. **Sparse** means one through four. **Cold** means zero. The natural cold cohort uses no preferences inferred from future ratings. All methods use popularity when no preference signal exists. Candidate Recall@100 and Recall@10 divide retrieved relevant movies by all relevant targets in the case. NDCG@10 uses binary gains and ideal DCG capped at ten. Cases receive equal weight.

## API

| Endpoint | Behavior |
| --- | --- |
| `GET /recommendations/{user_id}?limit=10&genres=Sci-Fi` | Ranked items with reasons, sources, strategy, version and counts. Repeat `genres` for multiple preferences. |
| `GET /items/{item_id}/similar?limit=5` | pgvector cosine neighbors of title/genre metadata, excluding the queried item. |
| `POST /interactions` | Transactional rating write. An identical retry returns the original event. Reusing a UUID with another payload returns 409. |
| `GET /health` | Database readiness, artifact state and version. |
| `GET /demo`, `GET /users/{user_id}/history`, `GET /evaluation` | Profile choices, recent ratings and measured results for the active run. |

Example write body

```json
{"user_id":900001,"movie_id":1,"rating":4.5,"request_id":"61bf60ac-0a75-490a-a806-3b4574d17364"}
```

IDs must be positive signed 32-bit integers. Result limits are 1–100. Unknown items return 404 and invalid parameters return 422. The server assigns event time.

### Storage and optional features

`DATABASE_URL` selects PostgreSQL. `ARTIFACT_DIR` contains immutable UUID directories with checksummed vectors, a sparse training matrix, CPU-loadable checkpoints and run evaluations. An atomic `CURRENT` replacement publishes a completed version. Database metadata and MLflow are recorded before promotion. Serving reloads after publication or a catalog revision. Missing, incompatible or checksum-invalid artifacts trigger database-backed content, genre or popularity fallback. Fallback popularity is refreshed when the catalog snapshot is loaded.

MLflow defaults to a local file store under `state/mlruns`. Set `MLFLOW_TRACKING_URI` to choose a different store. The Docker state volume persists artifacts and tracking data. API writes use source `api` and stay out of the default MovieLens training and evaluation queries.

For caching, run `REDIS_URL=redis://redis:6379/0 docker compose --profile cache up -d`. Responses expire after 120 seconds. Keys cover the version, catalog revision, viewer history, limits and genres. Cache outages fall through to inference.

For semantic content features, install `requirements-semantic.txt` in the native environment and pass `--semantic-model /absolute/path/to/local/model` to training. A local Sentence Transformers encoder replaces the title-hash component of the retrieval vector. Keep that directory available at serving time. The benchmark uses the hash/genre default. The pgvector endpoint uses its fixed 128-dimensional metadata vectors in either configuration.

## Production boundary

This prototype exercises transactional ingestion, versioned migrations, PostgreSQL constraints, retry-safe writes, CPU training, approximate retrieval, chronological evaluation, artifact promotion, fallback and measured HTTP latency. Source-controlled CI runs fixture tests against PostgreSQL and builds the frontend.

Real accounts require authentication, per-user authorization, retention and deletion policies, rate limiting, secrets management and TLS. Sustained load requires concurrency testing, background index refresh, monitoring, backup and rollback drills, and capacity planning for model state in each worker. Exposure-aware data, diversity and coverage analysis, drift measurement and controlled online experiments are needed to evaluate customer impact. MovieLens Latest Small uses selected viewers and explicit ratings.

## Dataset attribution

F. Maxwell Harper and Joseph A. Konstan. 2015. *The MovieLens Datasets: History and Context*. ACM Transactions on Interactive Intelligent Systems 5(4), Article 19. The source archive contains the synthetic fixture and aggregate evaluation results. MovieLens files, trained factors and rating histories are generated locally. [Paper](https://doi.org/10.1145/2827872) · [GroupLens license and citation](https://files.grouplens.org/datasets/movielens/ml-latest-small-README.html)

