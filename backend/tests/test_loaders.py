"""Tests for PDF, DOCX, and TXT document loaders."""

from pathlib import Path

import docx
import pymupdf
import pytest
from app.ingestion.loaders import clean_text, load_document


def test_clean_text_normalizes_whitespace() -> None:
    """Collapse horizontal spaces and excessive blank lines while keeping paragraphs."""
    raw = "  Hello    world \r\n\r\n\r\n  Second\t\tparagraph.  "
    assert clean_text(raw) == "Hello world\n\nSecond paragraph."


def test_load_txt_extracts_cleaned_content(tmp_path: Path) -> None:
    """TXT loader returns cleaned text on page 1."""
    file_path = tmp_path / "notes.txt"
    file_path.write_text("Line   one.\n\n\n\nLine two.", encoding="utf-8")

    loaded = load_document(file_path)
    assert loaded.total_pages == 1
    assert len(loaded.pages) == 1
    assert loaded.pages[0].page == 1
    assert loaded.pages[0].text == "Line one.\n\nLine two."


def test_load_docx_extracts_paragraphs_and_tables(tmp_path: Path) -> None:
    """DOCX loader extracts both paragraph text and table cells."""
    file_path = tmp_path / "sample.docx"
    document = docx.Document()
    document.add_paragraph("Project Policy")
    table = document.add_table(rows=1, cols=2)
    table.cell(0, 0).text = "Limit"
    table.cell(0, 1).text = "20 MB"
    document.save(str(file_path))

    loaded = load_document(file_path)
    assert loaded.total_pages == 1
    assert len(loaded.pages) == 1
    assert "Project Policy" in loaded.pages[0].text
    assert "Limit | 20 MB" in loaded.pages[0].text


def test_load_pdf_preserves_page_numbers_and_drops_empty_pages(tmp_path: Path) -> None:
    """PDF loader keeps 1-based page numbers and omits blank pages."""
    file_path = tmp_path / "sample.pdf"
    pdf = pymupdf.open()
    page1 = pdf.new_page()
    page1.insert_text((72, 72), "Page one content about retrieval.")
    pdf.new_page()  # Blank page 2 should be dropped.
    page3 = pdf.new_page()
    page3.insert_text((72, 72), "Page three content about voice.")
    pdf.save(str(file_path))
    pdf.close()

    loaded = load_document(file_path)
    assert loaded.total_pages == 3
    assert [p.page for p in loaded.pages] == [1, 3]
    assert "Page one content" in loaded.pages[0].text
    assert "Page three content" in loaded.pages[1].text


def test_load_unsupported_extension_raises(tmp_path: Path) -> None:
    """Unsupported extensions raise ValueError."""
    bad_file = tmp_path / "archive.zip"
    bad_file.write_bytes(b"PK\x03\x04")

    with pytest.raises(ValueError, match="Unsupported file type"):
        load_document(bad_file)
