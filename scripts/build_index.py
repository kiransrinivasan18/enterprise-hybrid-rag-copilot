"""Parse prepared documents, chunk with metadata, and persist FAISS + BM25 hybrid index."""

from __future__ import annotations

import json
import time
from pathlib import Path

from configs.settings import get_settings
from src.ingestion import chunk_document
from src.logging_config import configure_logging, get_logger
from src.retrieval import HybridRetriever, SentenceTransformerEmbedder
from src.schemas import DocumentChunk

logger = get_logger(__name__)


def main() -> None:
    settings = get_settings()
    configure_logging(settings.log_level)

    manifest_path = settings.docs_dir / "documents_manifest.json"
    if not manifest_path.exists():
        raise SystemExit(
            f"Manifest not found at {manifest_path}. Run `python -m scripts.prepare_data` first."
        )

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    t0 = time.perf_counter()
    all_chunks: list[DocumentChunk] = []
    skipped_files: list[dict[str, str]] = []
    org_chunks: dict[str, int] = {}
    fmt_chunks: dict[str, int] = {}

    for entry in manifest:
        fpath = Path(entry["absolute_path"])
        try:
            chunks = chunk_document(
                path=fpath,
                org=entry["org"],
                chunk_size=settings.chunk_size_chars,
                chunk_overlap=settings.chunk_overlap_chars,
                source_name=entry["source_file"],
            )
            if not chunks:
                skipped_files.append({"file": entry["source_file"], "reason": "empty_text"})
                continue
            all_chunks.extend(chunks)
            org_chunks[chunks[0].org] = org_chunks.get(chunks[0].org, 0) + len(chunks)
            fmt = entry["file_format"]
            fmt_chunks[fmt] = fmt_chunks.get(fmt, 0) + len(chunks)
        except Exception as exc:
            skipped_files.append({"file": entry["source_file"], "reason": str(exc)[:160]})
            logger.warning("Skipped document during ingestion", extra={"extra_fields": {"file": entry["source_file"], "error": str(exc)}})

    if not all_chunks:
        raise SystemExit("Zero chunks extracted from manifest documents.")

    print(f"[INFO] Extracted {len(all_chunks)} chunks from {len(manifest) - len(skipped_files)} files (skipped {len(skipped_files)}).")
    print(f"[INFO] Building dense FAISS index using {settings.embedding_model} on CPU...")

    embedder = SentenceTransformerEmbedder(settings.embedding_model)
    retriever = HybridRetriever.build(chunks=all_chunks, embedder=embedder, rrf_k=settings.rrf_k)
    retriever.save(settings.index_dir)

    stats = {
        "total_documents_in_manifest": len(manifest),
        "documents_indexed": len(manifest) - len(skipped_files),
        "documents_skipped": len(skipped_files),
        "total_chunks": len(all_chunks),
        "avg_chunk_chars": round(sum(c.char_count for c in all_chunks) / len(all_chunks), 1),
        "chunks_by_org": org_chunks,
        "chunks_by_format": fmt_chunks,
        "embedding_model": settings.embedding_model,
        "chunk_size_chars": settings.chunk_size_chars,
        "chunk_overlap_chars": settings.chunk_overlap_chars,
        "build_time_seconds": round(time.perf_counter() - t0, 2),
        "skipped_files_sample": skipped_files[:10],
    }
    stats_path = settings.index_dir / "index_stats.json"
    stats_path.write_text(json.dumps(stats, indent=2), encoding="utf-8")
    print(f"[OK] Saved index and stats -> {stats_path}")
    print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()
