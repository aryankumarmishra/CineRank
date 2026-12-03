import hashlib
import json
import logging
import os
import uuid
from pathlib import Path
import numpy as np
from scipy.sparse import csr_matrix, hstack, save_npz, load_npz
import torch
from .content import encode
from .engine import Engine
from .network import ranker


def root():
    return Path(os.getenv("ARTIFACT_DIR", "state/artifacts"))


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def save(version, e, checkpoints, config):
    directory = root() / version
    directory.mkdir(parents=True, exist_ok=False)
    np.savez_compressed(
        directory / "vectors.npz",
        **e.v,
        ids=list(e.items),
        users=list(e.users),
        counts=e.counts,
        content=e.metadata,
    )
    save_npz(directory / "positives.npz", e.matrix)
    torch.save(
        {**checkpoints, "ranker": e.ranker.state_dict()}, directory / "weights.pt"
    )
    config = {
        **config,
        "schema": 1,
        "files": {p.name: digest(p) for p in directory.iterdir()},
    }
    (directory / "manifest.json").write_text(json.dumps(config, indent=2))
    return directory


def promote(version):
    # Publish a fully written immutable directory by replacing one pointer.
    pointer = root() / f".current-{uuid.uuid4().hex}"
    pointer.write_text(version)
    pointer.replace(root() / "CURRENT")


def load(movies):
    pointer = root() / "CURRENT"
    if not pointer.is_file():
        return None
    try:
        version = str(uuid.UUID(pointer.read_text().strip()))
        directory = root() / version
        cfg = json.loads((directory / "manifest.json").read_text())
        files = ["vectors.npz", "positives.npz", "weights.pt"]
        if cfg["schema"] != 1 or any(
            digest(directory / name) != cfg["files"][name] for name in files
        ):
            raise ValueError("Artifact schema or checksum mismatch")
        by_id = {m["id"]: m for m in movies}
        with np.load(directory / "vectors.npz", allow_pickle=False) as arrays:
            old = [int(i) for i in arrays["ids"]]
            ids = set(old)
            added = [m for m in movies if m["id"] not in ids]
            catalog = [by_id[i] for i in old] + added
            v = {k: arrays[k] for k in ["item", "user", "mf_item", "mf_user"]}
            for k in ["item", "mf_item"]:
                v[k] = np.pad(v[k], ((0, len(added)), (0, 0)))
            counts = np.pad(arrays["counts"], (0, len(added)))
            # Re-encode current metadata so corrected titles and new movies are searchable.
            content = encode(catalog, cfg.get("semantic_model"))
            matrix = load_npz(directory / "positives.npz")
            matrix = hstack(
                [matrix, csr_matrix((matrix.shape[0], len(added)))], format="csr"
            )
            model = ranker()
            model.load_state_dict(
                torch.load(
                    directory / "weights.pt", map_location="cpu", weights_only=True
                )["ranker"]
            )
            return Engine(
                catalog, arrays["users"], v, content, counts, matrix, model.eval()
            ), cfg
    except (OSError, ValueError, RuntimeError, KeyError, EOFError, ImportError) as ex:
        logging.getLogger(__name__).warning("Model unavailable: %s", ex)
        return None
