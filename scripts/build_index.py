from __future__ import annotations

import argparse
import hashlib
import json

import numpy as np
from dotenv import load_dotenv

from retrieval.config import load_retrieval_config
from retrieval.embeddings import make_embedder
from retrieval.store import chunk_text_for_index, load_chunks


def main() -> None:
    load_dotenv()
    parser = argparse.ArgumentParser(description="Embed every chunk and save the index artifacts.")
    parser.add_argument("--config", default="configs/phase1.yaml")
    args = parser.parse_args()

    cfg = load_retrieval_config(args.config)
    chunks = load_chunks(cfg.chunks_file)
    if not chunks:
        raise SystemExit(f"{cfg.chunks_file} has no chunks. Run the Phase 0 ingestion first.")

    embedder = make_embedder(cfg.embedder.model, cfg.embedder.query_prefix, cfg.embedder.batch_size)
    vectors = embedder.embed_documents([chunk_text_for_index(c) for c in chunks])

    out = cfg.index_dir
    out.mkdir(parents=True, exist_ok=True)
    np.save(out / "embeddings.npy", vectors)
    (out / "chunk_ids.json").write_text(json.dumps([c.chunk_id for c in chunks]), encoding="utf-8")
    meta = {
        "model": cfg.embedder.model,
        "dim": int(vectors.shape[1]),
        "n_chunks": len(chunks),
        "chunks_sha256": hashlib.sha256(cfg.chunks_file.read_bytes()).hexdigest(),
    }
    (out / "index_meta.json").write_text(json.dumps(meta, indent=2, sort_keys=True), encoding="utf-8")
    print(f"Indexed {len(chunks)} chunks with {cfg.embedder.model} (dim {meta['dim']}) -> {out}")


if __name__ == "__main__":
    main()
