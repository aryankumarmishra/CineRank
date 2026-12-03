import argparse
import json
import os

os.environ.setdefault("OMP_NUM_THREADS", "1")
from .data import download, ingest
from .db import migrate

parser = argparse.ArgumentParser(prog="python -m cinerank")
cmd = parser.add_subparsers(dest="cmd", required=True)
cmd.add_parser("migrate")
dl = cmd.add_parser(
    "download",
    help="Download GroupLens Latest Small for research under its dataset terms",
)
dl.add_argument(
    "--accept-terms",
    required=True,
    action="store_true",
    help="Acknowledge https://files.grouplens.org/datasets/movielens/ml-latest-small-README.html",
)
dl.add_argument("--root", default="data")
imp = cmd.add_parser("import")
imp.add_argument("folder")
imp.add_argument(
    "--chunk-size", type=int, default=100000, help="Rating rows per ingestion batch"
)
imp.add_argument("--source", default="movielens")
tr = cmd.add_parser("train")
tr.add_argument("--source", default="movielens")
tr.add_argument("--epochs", type=int, default=8)
tr.add_argument(
    "--weights",
    action="append",
    help="Four comma-separated weights: CF,content,popularity,genre. Repeat for validation search.",
)
tr.add_argument(
    "--semantic-model", help="Path to a locally installed Sentence Transformer"
)
tr.add_argument("--output", default="reports/benchmark.json")
args = parser.parse_args()
if args.cmd == "migrate":
    migrate()
elif args.cmd == "download":
    print(download(args.root))
elif args.cmd == "import":
    print(ingest(args.folder, args.source, args.chunk_size))
else:
    from .train import run

    grid = (
        [[float(v) for v in w.split(",")] for w in args.weights]
        if args.weights
        else [
            [0.48, 0.19, 0.25, 0.08],
            [0.25, 0.15, 0.55, 0.05],
            [0.15, 0.06, 0.76, 0.03],
        ]
    )
    if args.epochs < 1:
        parser.error("--epochs must be positive")
    print(
        json.dumps(
            run(args.source, args.epochs, grid, args.semantic_model, args.output),
            indent=2,
        )
    )
