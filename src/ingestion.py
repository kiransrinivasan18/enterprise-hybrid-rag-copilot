"""Multi-format document loader (PDF, DOCX, MD, HTML, TXT) and structure-aware chunker."""

from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass
from pathlib import Path

from bs4 import BeautifulSoup
from docx import Document as DocxDocument
from pypdf import PdfReader

from src.schemas import DocumentChunk

SUPPORTED_EXTENSIONS = {".pdf", ".docx", ".md", ".markdown", ".html", ".htm", ".txt"}


@dataclass
class RawSection:
    text: str
    section: str = "General"
    page: int | None = None


def normalize_whitespace(text: str) -> str:
    text = text.replace("\x00", " ").replace("\r\n", "\n").replace("\r", "\n")
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def normalize_org_slug(name: str) -> str:
    slug = re.sub(r"[^a-z0-9]+", "_", name.lower()).strip("_")
    if "aventro" in slug:
        return "aventro_motors"
    if "cloudway" in slug:
        return "cloudway_24"
    return slug or "unknown"


def _detect_heading(line: str) -> str | None:
    stripped = line.strip()
    if not stripped or len(stripped) > 120:
        return None
    md_match = re.match(r"^#{1,4}\s+(.+)$", stripped)
    if md_match:
        return md_match.group(1).strip()
    num_match = re.match(r"^(\d+(\.\d+){0,2})\s+[A-Z][A-Za-z0-9 ,:&()/-]{2,80}$", stripped)
    if num_match:
        return stripped
    return None


def parse_pdf(path: Path) -> list[RawSection]:
    reader = PdfReader(str(path))
    sections: list[RawSection] = []
    for page_idx, page in enumerate(reader.pages, start=1):
        raw_text = page.extract_text() or ""
        cleaned = normalize_whitespace(raw_text)
        if not cleaned:
            continue
        first_line = cleaned.split("\n", 1)[0]
        heading = _detect_heading(first_line) or f"Page {page_idx}"
        sections.append(RawSection(text=cleaned, section=heading, page=page_idx))
    return sections


def parse_docx(path: Path) -> list[RawSection]:
    doc = DocxDocument(str(path))
    sections: list[RawSection] = []
    current_heading = "Overview"
    buffer: list[str] = []

    def flush() -> None:
        if buffer:
            joined = normalize_whitespace("\n".join(buffer))
            if joined:
                sections.append(RawSection(text=joined, section=current_heading, page=None))
            buffer.clear()

    for para in doc.paragraphs:
        txt = para.text.strip()
        if not txt:
            continue
        style_name = (para.style.name or "").lower() if para.style else ""
        if "heading" in style_name or style_name == "title":
            flush()
            current_heading = txt[:120]
        else:
            buffer.append(txt)

    # Also capture table rows as prose lines for pricing/SLA sheets
    for table in doc.tables:
        for row in table.rows:
            cells = [c.text.strip().replace("\n", " ") for c in row.cells if c.text.strip()]
            if cells:
                buffer.append(" | ".join(cells))

    flush()
    return sections


def parse_markdown_or_txt(path: Path) -> list[RawSection]:
    raw = path.read_text(encoding="utf-8", errors="ignore")
    sections: list[RawSection] = []
    current_heading = "Overview"
    buffer: list[str] = []

    def flush() -> None:
        if buffer:
            joined = normalize_whitespace("\n".join(buffer))
            if joined:
                sections.append(RawSection(text=joined, section=current_heading, page=None))
            buffer.clear()

    for line in raw.splitlines():
        heading = _detect_heading(line)
        if heading and line.lstrip().startswith("#"):
            flush()
            current_heading = heading
        else:
            buffer.append(line)
    flush()
    return sections


def parse_html(path: Path) -> list[RawSection]:
    raw = path.read_text(encoding="utf-8", errors="ignore")
    soup = BeautifulSoup(raw, "html.parser")
    for tag in soup(["script", "style", "nav", "footer"]):
        tag.decompose()

    sections: list[RawSection] = []
    current_heading = "Overview"
    buffer: list[str] = []

    def flush() -> None:
        if buffer:
            joined = normalize_whitespace("\n".join(buffer))
            if joined:
                sections.append(RawSection(text=joined, section=current_heading, page=None))
            buffer.clear()

    for elem in soup.find_all(["h1", "h2", "h3", "h4", "p", "li", "tr"]):
        text = elem.get_text(" | " if elem.name == "tr" else " ", strip=True)
        if not text:
            continue
        if elem.name in {"h1", "h2", "h3", "h4"}:
            flush()
            current_heading = text[:120]
        else:
            buffer.append(text)
    flush()
    if not sections:
        fallback = normalize_whitespace(soup.get_text("\n", strip=True))
        if fallback:
            sections.append(RawSection(text=fallback, section="Overview", page=None))
    return sections


def parse_document(path: Path) -> list[RawSection]:
    ext = path.suffix.lower()
    if ext == ".pdf":
        return parse_pdf(path)
    if ext == ".docx":
        return parse_docx(path)
    if ext in {".md", ".markdown", ".txt"}:
        return parse_markdown_or_txt(path)
    if ext in {".html", ".htm"}:
        return parse_html(path)
    raise ValueError(f"Unsupported file format: {ext}")


def split_text_with_overlap(text: str, chunk_size: int = 1200, chunk_overlap: int = 200) -> list[str]:
    """Split text respecting paragraph and sentence boundaries with character overlap."""
    if chunk_overlap >= chunk_size:
        raise ValueError("chunk_overlap must be smaller than chunk_size")
    cleaned = normalize_whitespace(text)
    if not cleaned:
        return []
    if len(cleaned) <= chunk_size:
        return [cleaned]

    chunks: list[str] = []
    start = 0
    total = len(cleaned)
    while start < total:
        end = min(start + chunk_size, total)
        if end < total:
            # Prefer paragraph break, then sentence boundary, then whitespace
            window = cleaned[start:end]
            split_at = window.rfind("\n\n")
            if split_at < chunk_size * 0.4:
                split_at = max(window.rfind(". "), window.rfind("? "), window.rfind("! "))
                if split_at >= chunk_size * 0.4:
                    split_at += 1
            if split_at < chunk_size * 0.4:
                split_at = window.rfind(" ")
            if split_at > 0:
                end = start + split_at
        piece = cleaned[start:end].strip()
        if piece:
            chunks.append(piece)
        if end >= total:
            break
        next_start = max(end - chunk_overlap, start + 1)
        start = next_start
    return chunks


def make_chunk_id(org: str, source_file: str, idx: int) -> str:
    digest = hashlib.sha1(f"{org}::{source_file}".encode("utf-8")).hexdigest()[:8]
    return f"{org}_{digest}_c{idx:04d}"


def chunk_document(
    path: Path,
    org: str,
    chunk_size: int = 1200,
    chunk_overlap: int = 200,
    source_name: str | None = None,
) -> list[DocumentChunk]:
    org_slug = normalize_org_slug(org)
    fname = source_name or path.name
    doc_id = hashlib.sha1(f"{org_slug}::{fname}".encode("utf-8")).hexdigest()[:12]
    sections = parse_document(path)
    chunks: list[DocumentChunk] = []
    counter = 0

    for sec in sections:
        pieces = split_text_with_overlap(sec.text, chunk_size=chunk_size, chunk_overlap=chunk_overlap)
        for piece in pieces:
            chunk_id = make_chunk_id(org_slug, fname, counter)
            chunks.append(
                DocumentChunk(
                    chunk_id=chunk_id,
                    doc_id=doc_id,
                    org=org_slug,
                    source_file=fname,
                    file_format=path.suffix.lower().lstrip("."),
                    section=sec.section,
                    page=sec.page,
                    text=piece,
                    char_count=len(piece),
                )
            )
            counter += 1
    return chunks
