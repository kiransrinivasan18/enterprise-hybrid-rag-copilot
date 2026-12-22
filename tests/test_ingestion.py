"""Unit tests for multi-format document parsing and metadata-preserving chunking."""

from pathlib import Path

import pytest
from docx import Document as DocxDocument

from src.ingestion import (
    chunk_document,
    normalize_org_slug,
    parse_html,
    parse_markdown_or_txt,
    split_text_with_overlap,
)


def test_normalize_org_slug():
    assert normalize_org_slug("Aventro Motors") == "aventro_motors"
    assert normalize_org_slug("CloudWay-24") == "cloudway_24"
    assert normalize_org_slug("CloudWay 24") == "cloudway_24"


def test_split_text_with_overlap_bounds():
    text = ("Paragraph sentence one. " * 40) + "\n\n" + ("Second paragraph detail. " * 40)
    chunks = split_text_with_overlap(text, chunk_size=400, chunk_overlap=80)
    assert len(chunks) >= 4
    assert all(len(c) <= 450 for c in chunks)
    # Overlap preserves context across consecutive chunks
    assert chunks[0][-30:] in chunks[1] or any(w in chunks[1] for w in chunks[0].split()[-5:])


def test_split_text_invalid_overlap():
    with pytest.raises(ValueError):
        split_text_with_overlap("hello world", chunk_size=100, chunk_overlap=100)


def test_parse_markdown_preserves_sections(tmp_path: Path):
    md = tmp_path / "policy.md"
    md.write_text("# Warranty\nBattery warranty lasts 8 years.\n\n## Exclusions\nWear items excluded.", encoding="utf-8")
    sections = parse_markdown_or_txt(md)
    assert len(sections) == 2
    assert sections[0].section == "Warranty"
    assert "8 years" in sections[0].text
    assert sections[1].section == "Exclusions"


def test_parse_html_strips_scripts(tmp_path: Path):
    html = tmp_path / "sla.html"
    html.write_text(
        "<html><script>alert(1)</script><body><h1>SLA</h1><p>Uptime is 99.9%.</p></body></html>",
        encoding="utf-8",
    )
    sections = parse_html(html)
    assert any(s.section == "SLA" for s in sections)
    full_text = " ".join(s.text for s in sections)
    assert "99.9%" in full_text
    assert "alert(1)" not in full_text


def test_chunk_docx_extracts_headings_and_tables(tmp_path: Path):
    docx_path = tmp_path / "pricing.docx"
    doc = DocxDocument()
    doc.add_heading("Pricing Tiers", level=1)
    doc.add_paragraph("Standard enterprise pricing starts at $1,200 per month.")
    table = doc.add_table(rows=2, cols=2)
    table.rows[0].cells[0].text = "Plan"
    table.rows[0].cells[1].text = "SLA"
    table.rows[1].cells[0].text = "Pro"
    table.rows[1].cells[1].text = "99.95%"
    doc.save(str(docx_path))

    chunks = chunk_document(docx_path, org="CloudWay 24", chunk_size=500, chunk_overlap=50)
    assert len(chunks) >= 1
    assert chunks[0].org == "cloudway_24"
    assert chunks[0].section == "Pricing Tiers"
    assert "99.95%" in chunks[0].text
