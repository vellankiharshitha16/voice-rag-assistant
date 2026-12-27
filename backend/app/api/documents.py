"""Document management API endpoints: upload, list, download, and delete."""

import logging
import re
from pathlib import Path
from uuid import uuid4

from fastapi import (
    APIRouter,
    BackgroundTasks,
    Depends,
    File,
    HTTPException,
    Request,
    UploadFile,
    status,
)
from fastapi.responses import FileResponse
from sqlalchemy import select
from sqlalchemy.orm import Session, sessionmaker

from app.config import Settings
from app.core.cache import QueryCache
from app.db import get_db
from app.ingestion.indexer import DocumentIndexer
from app.ingestion.loaders import SUPPORTED_EXTENSIONS
from app.models import Document
from app.schemas import DeleteDocumentResponse, DocumentListResponse, DocumentResponse

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/documents", tags=["documents"])

_READ_CHUNK_BYTES = 64 * 1024


def sanitize_filename(raw_name: str | None) -> str:
    """Strip directory components and replace unsafe characters in an uploaded filename."""
    base = Path(raw_name or "").name.strip()
    cleaned = re.sub(r"[^A-Za-z0-9._-]+", "_", base).strip("._")
    if not cleaned:
        return "document"
    return cleaned[:200]


def validate_file_signature(ext: str, header_bytes: bytes) -> bool:
    """Verify file magic bytes match the declared extension (.pdf, .docx, .txt)."""
    if ext == ".pdf":
        return header_bytes.lstrip().startswith(b"%PDF-")
    if ext == ".docx":
        return header_bytes.startswith((b"PK\x03\x04", b"PK\x05\x06"))
    if ext == ".txt":
        return b"\x00" not in header_bytes
    return False


def _process_document_background(
    doc_id: str,
    file_name: str,
    file_path: Path,
    session_factory: sessionmaker[Session],
    indexer: DocumentIndexer,
    query_cache: QueryCache | None = None,
) -> None:
    """Run document ingestion in a background worker thread and persist outcome."""
    db = session_factory()
    try:
        doc = db.get(Document, doc_id)
        if doc is None:
            return
        result = indexer.index_file(doc_id=doc_id, file_name=file_name, file_path=file_path)
        doc.status = "ready"
        doc.pages = result.pages
        doc.chunks = result.chunks
        doc.error_message = None
        db.commit()
        if query_cache is not None:
            query_cache.bump_version()
    except Exception as exc:
        logger.exception("Document ingestion failed for doc_id=%s", doc_id)
        db.rollback()
        doc = db.get(Document, doc_id)
        if doc is not None:
            doc.status = "failed"
            doc.error_message = str(exc)[:500]
            db.commit()
    finally:
        db.close()


@router.post(
    "",
    response_model=DocumentResponse,
    status_code=status.HTTP_202_ACCEPTED,
    summary="Upload and index a document",
)
async def upload_document(
    request: Request,
    background_tasks: BackgroundTasks,
    file: UploadFile = File(...),
    db: Session = Depends(get_db),
) -> DocumentResponse:
    """Accept a PDF, DOCX, or TXT upload (max 20 MB) and index it in the background."""
    settings: Settings = request.app.state.settings
    safe_name = sanitize_filename(file.filename)
    ext = Path(safe_name).suffix.lower()
    if ext not in SUPPORTED_EXTENSIONS:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Unsupported file type '{ext or 'none'}'. Allowed: PDF, DOCX, TXT.",
        )

    doc_id = str(uuid4())
    upload_dir = settings.UPLOAD_DIR
    upload_dir.mkdir(parents=True, exist_ok=True)
    dest_path = upload_dir / f"{doc_id}_{safe_name}"

    max_bytes = settings.MAX_UPLOAD_MB * 1024 * 1024
    total_bytes = 0
    header_bytes = b""
    try:
        with dest_path.open("wb") as out_file:
            while chunk := await file.read(_READ_CHUNK_BYTES):
                if not header_bytes:
                    header_bytes = chunk[:512]
                total_bytes += len(chunk)
                if total_bytes > max_bytes:
                    raise HTTPException(
                        status_code=status.HTTP_413_CONTENT_TOO_LARGE,
                        detail=f"File exceeds {settings.MAX_UPLOAD_MB} MB upload limit.",
                    )
                out_file.write(chunk)
    except HTTPException:
        dest_path.unlink(missing_ok=True)
        raise
    finally:
        await file.close()

    if total_bytes == 0:
        dest_path.unlink(missing_ok=True)
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Uploaded file is empty.",
        )

    if not validate_file_signature(ext, header_bytes):
        dest_path.unlink(missing_ok=True)
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"File content does not match declared {ext} format.",
        )

    doc = Document(
        id=doc_id,
        name=safe_name,
        status="processing",
        pages=0,
        chunks=0,
        file_path=str(dest_path),
    )
    db.add(doc)
    db.commit()
    db.refresh(doc)

    session_factory: sessionmaker[Session] = request.app.state.session_factory
    indexer: DocumentIndexer = request.app.state.indexer
    query_cache: QueryCache | None = getattr(request.app.state, "query_cache", None)
    background_tasks.add_task(
        _process_document_background,
        doc_id,
        safe_name,
        dest_path,
        session_factory,
        indexer,
        query_cache,
    )
    return DocumentResponse.model_validate(doc)


@router.get("", response_model=DocumentListResponse, summary="List uploaded documents")
def list_documents(db: Session = Depends(get_db)) -> DocumentListResponse:
    """Return all uploaded documents ordered from newest to oldest."""
    rows = db.scalars(select(Document).order_by(Document.created_at.desc())).all()
    items = [DocumentResponse.model_validate(row) for row in rows]
    return DocumentListResponse(documents=items, total=len(items))


@router.delete(
    "/{doc_id}",
    response_model=DeleteDocumentResponse,
    summary="Delete a document and its indexed chunks",
)
def delete_document(
    doc_id: str,
    request: Request,
    db: Session = Depends(get_db),
) -> DeleteDocumentResponse:
    """Delete a document's vectors, BM25 entries, uploaded file, and database record."""
    doc = db.get(Document, doc_id)
    if doc is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Document '{doc_id}' not found.",
        )

    indexer: DocumentIndexer = request.app.state.indexer
    indexer.delete_document(doc_id)

    query_cache: QueryCache | None = getattr(request.app.state, "query_cache", None)
    if query_cache is not None:
        query_cache.bump_version()

    Path(doc.file_path).unlink(missing_ok=True)
    db.delete(doc)
    db.commit()
    return DeleteDocumentResponse(id=doc_id, deleted=True)


@router.get("/{doc_id}/file", summary="Download or view an uploaded document file")
def get_document_file(doc_id: str, db: Session = Depends(get_db)) -> FileResponse:
    """Serve the original uploaded document so citation links can open it."""
    doc = db.get(Document, doc_id)
    if doc is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Document '{doc_id}' not found.",
        )
    file_path = Path(doc.file_path)
    if not file_path.exists():
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Stored file is missing on disk.",
        )
    return FileResponse(path=file_path, filename=doc.name)
