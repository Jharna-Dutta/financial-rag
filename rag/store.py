"""
Saving and loading the index.

The index is just two files:
  chunks.jsonl.gz  the text of every chunk plus its metadata (compressed)
  vectors.npz      the embedding of each chunk that has been embedded so far

They are separate so that embedding can be done over several runs.
"""
import gzip
import hashlib
import json
import os
from pathlib import Path

import numpy as np


def chunk_id(chunk):
    # The id is a hash of the chunk's file, page and text. The same chunk always
    # gets the same id, which is how we match a saved vector back to its chunk.
    key = f"{chunk['source_document']}|{chunk['page_number']}|{chunk['text']}"
    return hashlib.sha1(key.encode()).hexdigest()[:20]


def save_chunks(chunks, index_dir):
    # JSONL = one JSON object per line.
    with gzip.open(Path(index_dir) / "chunks.jsonl.gz", "wt", encoding="utf-8") as file:
        for chunk in chunks:
            file.write(json.dumps(chunk, ensure_ascii=False) + "\n")


def load_chunks(index_dir):
    with gzip.open(Path(index_dir) / "chunks.jsonl.gz", "rt", encoding="utf-8") as file:
        return [json.loads(line) for line in file]


def load_vectors(index_dir, model, dim):
    """Return {chunk_id: vector}. Empty if nothing has been embedded yet."""
    path = Path(index_dir) / "vectors.npz"
    if not path.exists():
        return {}

    saved = np.load(path)
    # Vectors from another model would give meaningless similarity scores.
    if str(saved["model"]) != model or saved["vectors"].shape[1] != dim:
        print(f"Ignoring {path}: built with a different embedding model or dimension")
        return {}

    return dict(zip(saved["ids"].tolist(), saved["vectors"]))


def save_vectors(vectors, index_dir, model):
    ids = list(vectors)
    matrix = np.stack([vectors[i] for i in ids]).astype(np.float16)  # float16 halves the size

    # Write to a temporary file first and then rename it. If the program is
    # stopped halfway through writing, the old file is still intact.
    temp_path = Path(index_dir) / "vectors.tmp.npz"
    np.savez_compressed(temp_path, ids=np.array(ids), model=np.array(model), vectors=matrix)
    os.replace(temp_path, Path(index_dir) / "vectors.npz")
