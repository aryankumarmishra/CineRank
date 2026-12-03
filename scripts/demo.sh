#!/bin/sh
set -eu
cd "$(dirname "$0")/.."
if [ "${1:-}" != "--accept-terms" ]; then
  echo "Review the MovieLens research terms before downloading:"
  echo "https://files.grouplens.org/datasets/movielens/ml-latest-small-README.html"
  echo "Then run ./scripts/demo.sh --accept-terms"
  exit 2
fi
mkdir -p data reports
docker compose build api web
docker compose up -d --wait db
docker compose run --rm api python -m cinerank download --accept-terms
docker compose run --rm api python -m cinerank import data/ml-latest-small
docker compose run --rm api python -m cinerank train
docker compose up -d api web
echo "Screening room: http://localhost:3000. API documentation: http://localhost:8100/docs"
