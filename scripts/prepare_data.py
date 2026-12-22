"""Download/discover RAG-Multi-Corpus (Aventro Motors + CloudWay 24) and normalize documents + Q&A ground truth."""

from __future__ import annotations

import argparse
import csv
import json
import re
import subprocess
from pathlib import Path
from typing import Any

from src.ingestion import SUPPORTED_EXTENSIONS, normalize_org_slug

DEFAULT_REPO_URL = "https://github.com/udayallu/RAG-Multi-Corpus.git"


def ensure_repo(repo_dir: Path, repo_url: str) -> None:
    if repo_dir.exists() and any(repo_dir.iterdir()):
        print(f"[INFO] Using existing corpus repository at {repo_dir}")
        return
    repo_dir.parent.mkdir(parents=True, exist_ok=True)
    print(f"[INFO] Cloning {repo_url} -> {repo_dir} (shallow clone)...")
    subprocess.run(["git", "clone", "--depth", "1", repo_url, str(repo_dir)], check=True)


def match_target_org(text: str, targets: set[str]) -> str | None:
    lowered = text.lower()
    for t in targets:
        if t in lowered:
            return normalize_org_slug(t)
    return None


def discover_documents(repo_dir: Path, target_orgs: set[str]) -> list[dict[str, Any]]:
    datasets_root = repo_dir / "datasets"
    search_root = datasets_root if datasets_root.exists() else repo_dir
    records: list[dict[str, Any]] = []
    for path in sorted(search_root.rglob("*")):
        if not path.is_file() or path.suffix.lower() not in SUPPORTED_EXTENSIONS:
            continue
        rel = path.relative_to(repo_dir).as_posix()
        if any(part.startswith(".") for part in path.relative_to(repo_dir).parts):
            continue
        org = match_target_org(rel, target_orgs)
        if org is None:
            continue
        records.append(
            {
                "org": org,
                "source_file": path.name,
                "relative_path": rel,
                "absolute_path": str(path.resolve()),
                "file_format": path.suffix.lower().lstrip("."),
                "size_bytes": path.stat().st_size,
            }
        )
    return records


def _extract_first(row: dict[str, Any], keys: list[str], default: Any = None) -> Any:
    lowered = {k.lower().strip(): v for k, v in row.items()}
    for k in keys:
        if k in lowered and lowered[k] not in (None, "", []):
            return lowered[k]
    return default


def _extract_source_list(val: Any) -> list[str]:
    if val is None:
        return []
    if isinstance(val, str):
        # Handle JSON-encoded list or comma/semicolon-separated filenames
        stripped = val.strip()
        if stripped.startswith("["):
            try:
                parsed = json.loads(stripped)
                return _extract_source_list(parsed)
            except Exception:
                pass
        return [Path(part.strip()).name for part in re.split(r"[;|,]", stripped) if part.strip()]
    if isinstance(val, list):
        out: list[str] = []
        for item in val:
            if isinstance(item, str):
                out.append(Path(item.strip()).name)
            elif isinstance(item, dict):
                fn = _extract_first(
                    item,
                    ["file", "filename", "file_name", "source", "source_file", "document", "doc_name", "path", "doc_id"],
                )
                if fn:
                    out.append(Path(str(fn)).name)
        return sorted(set(out))
    if isinstance(val, dict):
        return _extract_source_list([val])
    return []


def _extract_snippets(val: Any) -> list[str]:
    if not val:
        return []
    if isinstance(val, str):
        return [val.strip()] if val.strip() else []
    if isinstance(val, list):
        snippets: list[str] = []
        for item in val:
            if isinstance(item, str) and item.strip():
                snippets.append(item.strip())
            elif isinstance(item, dict):
                txt = _extract_first(item, ["text", "snippet", "quote", "content", "fact", "passage", "excerpt"])
                if txt:
                    snippets.append(str(txt).strip())
        return snippets
    return []


def _iter_rows_from_file(path: Path) -> list[dict[str, Any]]:
    ext = path.suffix.lower()
    if ext == ".csv":
        with path.open("r", encoding="utf-8", errors="ignore", newline="") as fh:
            return list(csv.DictReader(fh))
    if ext == ".jsonl":
        rows = []
        with path.open("r", encoding="utf-8", errors="ignore") as fh:
            for line in fh:
                if line.strip():
                    obj = json.loads(line)
                    if isinstance(obj, dict):
                        rows.append(obj)
        return rows
    if ext == ".json":
        data = json.loads(path.read_text(encoding="utf-8", errors="ignore"))
        if isinstance(data, list):
            return [r for r in data if isinstance(r, dict)]
        if isinstance(data, dict):
            for key in ("data", "items", "queries", "qa", "questions", "records", "examples"):
                if isinstance(data.get(key), list):
                    return [r for r in data[key] if isinstance(r, dict)]
            # Sometimes keyed by ID or org name
            if all(isinstance(v, dict) for v in data.values()):
                return list(data.values())
    return []


def discover_qa(
    repo_dir: Path,
    doc_filenames: set[str],
    target_orgs: set[str],
    include_all_orgs: bool = False,
) -> list[dict[str, Any]]:
    candidate_dirs = [repo_dir / "metadata", repo_dir / "datasets", repo_dir / "bechmark", repo_dir / "benchmark"]
    qa_files: list[Path] = []
    for cdir in candidate_dirs:
        if cdir.exists():
            qa_files.extend(
                p for p in cdir.rglob("*") if p.is_file() and p.suffix.lower() in {".json", ".jsonl", ".csv"}
            )
    qa_files = sorted(set(qa_files))
    print(f"[INFO] Inspecting {len(qa_files)} JSON/JSONL/CSV metadata files...")

    normalized: list[dict[str, Any]] = []
    seen_questions: set[str] = set()
    doc_stems = {Path(fn).stem.lower() for fn in doc_filenames}
    doc_lower = {fn.lower() for fn in doc_filenames}

    for qfile in qa_files:
        try:
            rows = _iter_rows_from_file(qfile)
        except Exception:
            continue
        if not rows or not isinstance(rows[0], dict):
            continue
        keys = set(k.lower().strip() for k in rows[0].keys())
        if not (keys & {"question", "query", "prompt", "q"}):
            continue

        print(f"  -> Found Q&A candidate: {qfile.relative_to(repo_dir)} ({len(rows)} rows, keys={sorted(keys)[:12]})")
        for idx, row in enumerate(rows):
            question = _extract_first(row, ["question", "query", "prompt", "q"])
            if not question:
                continue
            question_str = str(question).strip()
            q_norm = question_str.lower()
            if q_norm in seen_questions:
                continue

            answer = str(_extract_first(row, ["answer", "ground_truth", "expected_answer", "reference_answer", "a"], "")).strip()
            q_type = str(_extract_first(row, ["category", "query_type", "type", "question_type"], "general")).strip().lower()
            raw_org = str(_extract_first(row, ["org", "organization", "company", "entity", "domain", "corpus"], "")).strip()
            sources_raw = _extract_first(
                row,
                [
                    "sources", "source_files", "source_file", "files", "documents",
                    "ground_truth_docs", "relevant_docs", "gold_docs", "supporting_files",
                    "supporting_facts", "evidence", "citations", "file", "source",
                ],
            )
            source_files = _extract_source_list(sources_raw)
            snippets = _extract_snippets(
                _extract_first(row, ["supporting_facts", "snippets", "evidence", "quotes", "context", "contexts"])
            )

            org_match = match_target_org(f"{raw_org} {qfile.as_posix()} {' '.join(source_files)}", target_orgs)
            source_hits = [
                sf for sf in source_files if sf.lower() in doc_lower or Path(sf).stem.lower() in doc_stems
            ]

            if not include_all_orgs and not org_match and not source_hits:
                continue

            seen_questions.add(q_norm)
            normalized.append(
                {
                    "id": str(_extract_first(row, ["id", "query_id", "qid"], f"{qfile.stem}_{idx:04d}")),
                    "org": org_match or normalize_org_slug(raw_org or "mixed"),
                    "question": question_str,
                    "answer": answer,
                    "query_type": q_type,
                    "relevant_files": source_hits or source_files,
                    "supporting_snippets": snippets[:5],
                    "origin_file": str(qfile.relative_to(repo_dir).as_posix()),
                }
            )
    return normalized


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare Aventro Motors + CloudWay 24 corpus and eval Q&A.")
    parser.add_argument("--repo-dir", type=Path, default=Path("data/raw/RAG-Multi-Corpus"))
    parser.add_argument("--repo-url", type=str, default=DEFAULT_REPO_URL)
    parser.add_argument("--out-dir", type=Path, default=Path("data/processed"))
    parser.add_argument("--orgs", type=str, default="aventro,cloudway", help="Comma-separated org substrings.")
    parser.add_argument("--include-all-orgs", action="store_true")
    args = parser.parse_args()

    target_orgs = {o.strip().lower() for o in args.orgs.split(",") if o.strip()}
    ensure_repo(args.repo_dir, args.repo_url)

    docs = discover_documents(args.repo_dir, target_orgs)
    if not docs:
        raise SystemExit(
            f"No matching documents found under {args.repo_dir} for orgs={target_orgs}. "
            "Inspect directory names and re-run with --orgs."
        )

    args.out_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = args.out_dir / "documents_manifest.json"
    manifest_path.write_text(json.dumps(docs, indent=2), encoding="utf-8")

    org_counts: dict[str, int] = {}
    fmt_counts: dict[str, int] = {}
    for d in docs:
        org_counts[d["org"]] = org_counts.get(d["org"], 0) + 1
        fmt_counts[d["file_format"]] = fmt_counts.get(d["file_format"], 0) + 1

    print(f"[OK] Saved {len(docs)} documents -> {manifest_path}")
    print(f"     By org:    {org_counts}")
    print(f"     By format: {fmt_counts}")

    qa_items = discover_qa(
        args.repo_dir,
        doc_filenames={d["source_file"] for d in docs},
        target_orgs=target_orgs,
        include_all_orgs=args.include_all_orgs,
    )
    qa_path = args.out_dir / "eval_qa.jsonl"
    with qa_path.open("w", encoding="utf-8") as fh:
        for item in qa_items:
            fh.write(json.dumps(item, ensure_ascii=False) + "\n")

    qa_orgs: dict[str, int] = {}
    qa_types: dict[str, int] = {}
    for q in qa_items:
        qa_orgs[q["org"]] = qa_orgs.get(q["org"], 0) + 1
        qa_types[q["query_type"]] = qa_types.get(q["query_type"], 0) + 1

    print(f"[OK] Saved {len(qa_items)} ground-truth Q&A pairs -> {qa_path}")
    print(f"     By org:  {qa_orgs}")
    print(f"     By type: {qa_types}")
    if not qa_items:
        print("[WARN] Zero Q&A items matched automatically. Inspect printed candidate keys or re-run with --include-all-orgs.")


if __name__ == "__main__":
    main()
