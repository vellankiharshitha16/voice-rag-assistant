"""Document loaders for PDF, DOCX, and plain-text files."""

import logging
import re
from dataclasses import dataclass
from pathlib import Path

import docx
import pymupdf

logger = logging.getLogger(__name__)

SUPPORTED_EXTENSIONS = {".pdf", ".docx", ".txt"}


@dataclass(slots=True)
class PageContent:
    """Extracted text for a single document page (1-indexed)."""

    page: int
    text: str


@dataclass(slots=True)
class LoadedDocument:
    """Normalized document pages and original page count."""

    pages: list[PageContent]
    total_pages: int


def clean_text(text: str) -> str:
    """Normalize line breaks and collapse redundant horizontal whitespace."""
    normalized = text.replace("\r\n", "\n").replace("\r", "\n")
    # Collapse spaces/tabs on each line while preserving paragraph boundaries.
    lines = [re.sub(r"[ \t]+", " ", line).strip() for line in normalized.split("\n")]
    joined = "\n".join(lines)
    # Collapse 3+ consecutive newlines to a single paragraph break.
    return re.sub(r"\n{3,}", "\n\n", joined).strip()


def _ocr_pdf_page(page: pymupdf.Page) -> str:
    """Run optional local OCR (dev dependency: pytesseract + Pillow + tesseract-ocr binary)."""
    try:
        import pytesseract
        from PIL import Image
    except ImportError:
        logger.warning(
            "OCR requested (ENABLE_OCR=true), but optional pytesseract/Pillow are not installed."
        )
        return ""

    try:
        pixmap = page.get_pixmap(dpi=200)
        image = Image.frombytes("RGB", [pixmap.width, pixmap.height], pixmap.samples)
        return pytesseract.image_to_string(image)
    except Exception as exc:  # pragma: no cover - depends on external tesseract binary
        logger.warning("OCR fallback failed on page %d: %s", page.number + 1, exc)
        return ""


def load_pdf(file_path: Path, enable_ocr: bool = False) -> LoadedDocument:
    """Extract cleaned per-page text from a PDF file, dropping empty pages."""
    pages: list[PageContent] = []
    with pymupdf.open(file_path) as doc:
        total_pages = len(doc)
        for index, page in enumerate(doc, start=1):
            text = clean_text(page.get_text("text"))
            if not text and enable_ocr:
                text = clean_text(_ocr_pdf_page(page))
            if text:
                pages.append(PageContent(page=index, text=text))
    return LoadedDocument(pages=pages, total_pages=total_pages)


def load_docx(file_path: Path) -> LoadedDocument:
    """Extract cleaned paragraphs and table text from a DOCX file."""
    document = docx.Document(str(file_path))
    parts: list[str] = [p.text for p in document.paragraphs if p.text.strip()]
    for table in document.tables:
        for row in table.rows:
            cells = [cell.text.strip() for cell in row.cells if cell.text.strip()]
            if cells:
                parts.append(" | ".join(cells))

    cleaned = clean_text("\n\n".join(parts))
    pages = [PageContent(page=1, text=cleaned)] if cleaned else []
    return LoadedDocument(pages=pages, total_pages=1)


def load_txt(file_path: Path) -> LoadedDocument:
    """Extract cleaned text from a UTF-8 plain-text file."""
    raw = file_path.read_text(encoding="utf-8", errors="replace")
    cleaned = clean_text(raw)
    pages = [PageContent(page=1, text=cleaned)] if cleaned else []
    return LoadedDocument(pages=pages, total_pages=1)


_LOADERS = {
    ".pdf": lambda path, ocr: load_pdf(path, enable_ocr=ocr),
    ".docx": lambda path, _ocr: load_docx(path),
    ".txt": lambda path, _ocr: load_txt(path),
}


def load_document(file_path: Path, enable_ocr: bool = False) -> LoadedDocument:
    """Load a supported document (.pdf, .docx, .txt) and return cleaned pages."""
    ext = file_path.suffix.lower()
    loader = _LOADERS.get(ext)
    if loader is None:
        raise ValueError(f"Unsupported file type: {ext or 'unknown'}")
    return loader(file_path, enable_ocr)
