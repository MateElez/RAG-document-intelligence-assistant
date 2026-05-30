import re
from pathlib import Path

from pypdf import PdfReader
from pypdf.errors import PdfReadError

from app.services.chunking import chunk_text
from app.services.embeddings import EmbeddingError, embed_chunks
from app.services.vector_store import VectorStore, VectorStoreError

UPLOAD_DIR = Path(__file__).resolve().parents[2] / "data" / "uploads"


class IngestionError(Exception):
    """Raised when a file cannot be saved or parsed."""


def _ensure_upload_dir() -> Path:
    UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
    return UPLOAD_DIR


def _sanitize_filename(filename: str) -> str:
    name = Path(filename).name
    if not name or name in (".", ".."):
        raise IngestionError("Invalid filename")
    if not name.lower().endswith(".pdf"):
        raise IngestionError("Only PDF files are accepted")
    return name


def _validate_pdf_content(content: bytes) -> None:
    if not content:
        raise IngestionError("Empty file")
    if not content.startswith(b"%PDF"):
        raise IngestionError("File is not a valid PDF")


def save_pdf(content: bytes, filename: str) -> Path:
    _validate_pdf_content(content)
    safe_name = _sanitize_filename(filename)
    destination = _ensure_upload_dir() / safe_name
    destination.write_bytes(content)
    return destination


def _normalize_text(text: str) -> str:
    text = text.replace("\x00", "")
    lines = [line.rstrip() for line in text.splitlines()]
    text = "\n".join(lines)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def extract_text_from_pdf(path: Path) -> str:
    try:
        reader = PdfReader(str(path))
    except PdfReadError as exc:
        raise IngestionError("Invalid or corrupted PDF file") from exc
    except Exception as exc:
        raise IngestionError("Failed to read PDF file") from exc

    if reader.is_encrypted:
        raise IngestionError("Encrypted PDFs are not supported")

    if len(reader.pages) == 0:
        raise IngestionError("PDF contains no pages")

    page_texts: list[str] = []
    for page in reader.pages:
        try:
            page_texts.append(page.extract_text() or "")
        except Exception as exc:
            raise IngestionError("Failed to extract text from PDF page") from exc

    return _normalize_text("\n".join(page_texts))


def ingest_pdf(
    content: bytes,
    filename: str,
    *,
    store: VectorStore | None = None,
) -> dict[str, str | int]:
    path = save_pdf(content, filename)
    text = extract_text_from_pdf(path)

    if store is not None and text:
        chunks = chunk_text(text)
        if chunks:
            try:
                embedded = embed_chunks([c["text"] for c in chunks])
                store.add_embeddings(embedded)
            except (EmbeddingError, VectorStoreError) as exc:
                raise IngestionError(str(exc)) from exc

    return {"filename": path.name, "text_length": len(text)}
