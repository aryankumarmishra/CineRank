# MovieLens Latest Small results

**Default ranker: weighted hybrid.** Validation NDCG@10 was 0.20618 for weighted and 0.20441 for learned across 288 cases. The two rankers saw the same retrieved candidates. On test, the weighted hybrid produced the highest Recall@10 in this run. Item-neighbor CF achieved the highest candidate Recall@100 and NDCG@10. Differences are descriptive point estimates.

The chronological protocol, training objectives and cohort definitions appear in the [README](../README.md). All rows below use the same eligible catalog and timestamped cases within each split. Cold viewers receive the same popularity fallback from all methods.

| Run detail | Recorded value |
| --- | --- |
| Artifact version | 487bd22b-cbd9-45e8-838e-6fd0828b2f4d |
| MLflow run | 66f51c1f175b4ab39302766ff15d13b2 |
| Input | 100,836 ratings, 610 viewers, 9,742 films |
| Eligible evaluation catalog | 7,056 films |
| Train / validation / test events | 70,585 / 15,125 / 15,126 |
| Inner ranker holdout begins | 2008-12-21 16:42:55 UTC |
| Validation begins | 2013-08-18 10:49:29 UTC |
| Test begins | 2016-11-19 08:04:22 UTC |
| Epochs / seed / embedding width | 8 / 42 / 32 |
| Ranker training rows / positive labels | 9,408 / 1,049 |
| Selected weights, CF / content / popularity / genre | 0.15 / 0.06 / 0.76 / 0.03 |

## Test metrics

### All · 227 cases

| Method | Candidate Recall@100 | Recall@10 | NDCG@10 |
| --- | ---: | ---: | ---: |
| Global popularity | 0.42732 | 0.11473 | 0.17209 |
| Content only | 0.20662 | 0.06239 | 0.09542 |
| User-neighbor CF | 0.42149 | 0.13297 | 0.18976 |
| Item-neighbor CF | 0.45178 | 0.13398 | 0.19850 |
| Matrix factorization | 0.42136 | 0.11950 | 0.17363 |
| Neural CF interaction MLP | 0.42046 | 0.11251 | 0.16704 |
| Two-tower CF | 0.37984 | 0.10340 | 0.14908 |
| Full pipeline · weighted | 0.36518 | 0.13723 | 0.19521 |
| Full pipeline · learned | 0.36518 | 0.13556 | 0.19512 |

### Established · 95 cases

| Method | Candidate Recall@100 | Recall@10 | NDCG@10 |
| --- | ---: | ---: | ---: |
| Global popularity | 0.34168 | 0.07770 | 0.10385 |
| Content only | 0.05632 | 0.00860 | 0.00869 |
| User-neighbor CF | 0.36718 | 0.09896 | 0.11133 |
| Item-neighbor CF | 0.38163 | 0.10928 | 0.13090 |
| Matrix factorization | 0.33197 | 0.08530 | 0.10246 |
| Neural CF interaction MLP | 0.33165 | 0.08090 | 0.09917 |
| Two-tower CF | 0.27131 | 0.05933 | 0.07396 |
| Full pipeline · weighted | 0.24633 | 0.10060 | 0.12168 |
| Full pipeline · learned | 0.24633 | 0.09742 | 0.12385 |

### Sparse · 66 cases

| Method | Candidate Recall@100 | Recall@10 | NDCG@10 |
| --- | ---: | ---: | ---: |
| Global popularity | 0.47450 | 0.12067 | 0.18344 |
| Content only | 0.12615 | 0.04012 | 0.05671 |
| User-neighbor CF | 0.41774 | 0.15280 | 0.23342 |
| Item-neighbor CF | 0.50112 | 0.14141 | 0.23532 |
| Matrix factorization | 0.46797 | 0.12612 | 0.19073 |
| Neural CF interaction MLP | 0.46533 | 0.10843 | 0.17277 |
| Two-tower CF | 0.41247 | 0.10813 | 0.14733 |
| Full pipeline · weighted | 0.39799 | 0.16508 | 0.23727 |
| Full pipeline · learned | 0.39799 | 0.16393 | 0.23383 |

### Cold · 66 cases

| Method | Candidate Recall@100 | Recall@10 | NDCG@10 |
| --- | ---: | ---: | ---: |
| Global popularity | 0.50342 | 0.16210 | 0.25898 |
| Content only | 0.50342 | 0.16210 | 0.25898 |
| User-neighbor CF | 0.50342 | 0.16210 | 0.25898 |
| Item-neighbor CF | 0.50342 | 0.16210 | 0.25898 |
| Matrix factorization | 0.50342 | 0.16210 | 0.25898 |
| Neural CF interaction MLP | 0.50342 | 0.16210 | 0.25898 |
| Two-tower CF | 0.50342 | 0.16210 | 0.25898 |
| Full pipeline · weighted | 0.50342 | 0.16210 | 0.25898 |
| Full pipeline · learned | 0.50342 | 0.16210 | 0.25898 |

## Validation metrics

### All · 288 cases

| Method | Candidate Recall@100 | Recall@10 | NDCG@10 |
| --- | ---: | ---: | ---: |
| Global popularity | 0.49210 | 0.14564 | 0.19677 |
| Content only | 0.26516 | 0.08214 | 0.11096 |
| User-neighbor CF | 0.49397 | 0.15570 | 0.20953 |
| Item-neighbor CF | 0.49489 | 0.15490 | 0.20925 |
| Matrix factorization | 0.47751 | 0.13775 | 0.18950 |
| Neural CF interaction MLP | 0.47073 | 0.13203 | 0.18184 |
| Two-tower CF | 0.42799 | 0.12785 | 0.16864 |
| Full pipeline · weighted | 0.44561 | 0.15841 | 0.20618 |
| Full pipeline · learned | 0.44561 | 0.15424 | 0.20441 |

### Established · 106 cases

| Method | Candidate Recall@100 | Recall@10 | NDCG@10 |
| --- | ---: | ---: | ---: |
| Global popularity | 0.42876 | 0.11231 | 0.14614 |
| Content only | 0.09107 | 0.02083 | 0.02515 |
| User-neighbor CF | 0.45676 | 0.14026 | 0.17392 |
| Item-neighbor CF | 0.43918 | 0.13723 | 0.17206 |
| Matrix factorization | 0.41033 | 0.10282 | 0.13917 |
| Neural CF interaction MLP | 0.39558 | 0.09602 | 0.12689 |
| Two-tower CF | 0.32107 | 0.08055 | 0.10470 |
| Full pipeline · weighted | 0.34946 | 0.13550 | 0.16223 |
| Full pipeline · learned | 0.34946 | 0.12341 | 0.15557 |

### Sparse · 91 cases

| Method | Candidate Recall@100 | Recall@10 | NDCG@10 |
| --- | ---: | ---: | ---: |
| Global popularity | 0.52025 | 0.15391 | 0.20495 |
| Content only | 0.19539 | 0.05950 | 0.07432 |
| User-neighbor CF | 0.49357 | 0.15320 | 0.21298 |
| Item-neighbor CF | 0.51694 | 0.15417 | 0.21429 |
| Matrix factorization | 0.49555 | 0.14000 | 0.19007 |
| Neural CF interaction MLP | 0.49126 | 0.12982 | 0.18013 |
| Two-tower CF | 0.44277 | 0.13457 | 0.16422 |
| Full pipeline · weighted | 0.46548 | 0.16729 | 0.21602 |
| Full pipeline · learned | 0.46548 | 0.16820 | 0.21816 |

### Cold · 91 cases

| Method | Candidate Recall@100 | Recall@10 | NDCG@10 |
| --- | ---: | ---: | ---: |
| Global popularity | 0.53773 | 0.17620 | 0.24755 |
| Content only | 0.53773 | 0.17620 | 0.24755 |
| User-neighbor CF | 0.53773 | 0.17620 | 0.24755 |
| Item-neighbor CF | 0.53773 | 0.17620 | 0.24755 |
| Matrix factorization | 0.53773 | 0.17620 | 0.24755 |
| Neural CF interaction MLP | 0.53773 | 0.17620 | 0.24755 |
| Two-tower CF | 0.53773 | 0.17620 | 0.24755 |
| Full pipeline · weighted | 0.53773 | 0.17620 | 0.24755 |
| Full pipeline · learned | 0.53773 | 0.17620 | 0.24755 |

## HTTP latency

120 serial GET requests for ten existing-user recommendations, rotating over viewer IDs 1–8 after one warm-up each. One local Uvicorn worker read history from PostgreSQL for each request. Redis was disabled. A persistent httpx connection measured end-to-end time through JSON decoding. The Next.js proxy was outside the timed route.

| Metric | Milliseconds |
| --- | ---: |
| MEAN | 5.94 |
| P50 | 5.66 |
| P95 | 8.91 |
| P99 | 11.08 |
| MAX | 12.08 |

Linux x86_64, two-CPU cgroup quota, one BLAS/OpenMP/PyTorch inference thread, Python 3.12.14, PyTorch 2.8.0+cpu, FAISS 1.12.0, PostgreSQL 16.16 (Debian 16.16-1.pgdg12+1). These timings cover warm, single-client requests.

## Verification record

- **18 Pytest cases passed.** The fixture suite used a real PostgreSQL schema with pgvector. It exercised timestamp isolation, training-feature invariance to future ratings, metric denominators, deduplication, seen exclusion, missing and corrupt checkpoints, genre onboarding, zero-rating movies, post-promotion catalog additions, bounded queries, write retries and transaction rollback. Five third-party deprecation warnings were emitted by FAISS/MLflow.
- **Dataset command and import passed.** The pinned archive checksum matched. Re-importing Latest Small in 8,192-row batches left exactly 100,836 MovieLens interactions.
- **Live API verification passed.** Viewer 1 received ten hybrid results with zero seen overlap. New viewer 769200770 received popularity and then Sci-Fi onboarding. The server stored a 4.5 rating for movie 2311 as SQL event 302511. The following response excluded it under the same artifact version.
- **Optional paths checked.** A real Redis 7.4.2 instance served a cache hit and invalidated the response after a rating. A local all-MiniLM-L6-v2 encoder produced normalized 404-dimensional content vectors in a small smoke check. The MovieLens quality tables use the default encoder.
- **Frontend build passed.** Next.js completed its optimized build and strict TypeScript checks. The local frontend and API proxy served HTTP requests.
- **Environment limits.** PostgreSQL/pgvector ran through Docker Compose, and the Compose configuration validated. Python and Node ran natively on the same host. End-to-end builds of both application images were unverified with less than 1 GiB remaining on the nested Docker filesystem. The managed browser relay timed out and its control runtime could not initialize, so interactive browser QA was unverified. GitHub Actions is configured for future runs.

Machine-readable measurements are in [benchmark.json](benchmark.json) and [verification.json](verification.json).
