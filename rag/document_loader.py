"""UTF-8 knowledge document loader, metadata validator, and manifest builder (Phase 12)."""

import hashlib
import json
from pathlib import Path
import re
from typing import Any

from rag.models import KnowledgeDocument

REQUIRED_METADATA_FIELDS: tuple[str, ...] = (
    "document_id",
    "title",
    "category",
    "source_type",
    "source_path",
    "description",
    "version",
)

SUPPORTED_EXTENSIONS: tuple[str, ...] = (".md", ".txt")
_FRONTMATTER_RE = re.compile(r"\A---\r?\n(.*?)\r?\n---\r?\n(.*)$", re.DOTALL)


def _compute_sha256_text(text: str) -> str:
    """Compute canonical SHA-256 hex digest over normalized UTF-8 text."""
    normalized = "\n".join(line.strip() for line in text.strip().splitlines())
    return hashlib.sha256(normalized.encode("utf-8")).hexdigest()


def _parse_frontmatter(raw_text: str, file_path: Path) -> tuple[dict[str, Any], str]:
    """Parse key: value YAML-style frontmatter without external YAML dependency."""
    match = _FRONTMATTER_RE.match(raw_text)
    if not match:
        raise ValueError(
            f"Document {file_path} is missing valid '---' frontmatter metadata block."
        )
    header_block, body = match.group(1), match.group(2).strip()
    meta: dict[str, Any] = {}
    for line_no, raw_line in enumerate(header_block.splitlines(), start=1):
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        if ":" not in line:
            raise ValueError(
                f"Invalid frontmatter syntax in {file_path} line {line_no}: {raw_line!r}."
            )
        key, raw_val = line.split(":", 1)
        key = key.strip()
        val = raw_val.strip()
        if val.startswith("[") and val.endswith("]"):
            inner = val[1:-1].strip()
            items = [x.strip().strip("\"'") for x in inner.split(",") if x.strip()] if inner else []
            meta[key] = tuple(items)
        else:
            meta[key] = val.strip("\"'")
    return meta, body


def load_single_document(file_path: Path, base_dir: Path | None = None) -> KnowledgeDocument:
    """Load, UTF-8 decode, and strictly validate a single Markdown or text document."""
    if file_path.suffix.lower() not in SUPPORTED_EXTENSIONS:
        raise ValueError(
            f"Unsupported knowledge file extension {file_path.suffix!r} for {file_path}."
        )
    try:
        raw_text = file_path.read_text(encoding="utf-8")
    except UnicodeDecodeError as exc:
        raise ValueError(f"Document {file_path} is not valid UTF-8 text: {exc}") from exc

    if not raw_text.strip():
        raise ValueError(f"Knowledge document {file_path} is empty.")

    meta, body = _parse_frontmatter(raw_text, file_path)
    if not body:
        raise ValueError(f"Knowledge document {file_path} has empty body content.")

    for field in REQUIRED_METADATA_FIELDS:
        value = meta.get(field)
        if not value or not str(value).strip():
            raise ValueError(
                f"Document {file_path} missing required metadata field {field!r}."
            )

    resolved_source_path = str(meta["source_path"]).replace("\\", "/")
    if base_dir is not None:
        try:
            actual_rel = file_path.resolve().relative_to(base_dir.resolve()).as_posix()
            if not resolved_source_path:
                resolved_source_path = actual_rel
        except ValueError:
            pass

    return KnowledgeDocument(
        document_id=str(meta["document_id"]).strip(),
        title=str(meta["title"]).strip(),
        category=str(meta["category"]).strip(),
        source_type=str(meta["source_type"]).strip(),
        source_path=resolved_source_path,
        description=str(meta["description"]).strip(),
        version=str(meta["version"]).strip(),
        content=body,
        content_hash=_compute_sha256_text(body),
        kpis=tuple(meta.get("kpis", ())) if isinstance(meta.get("kpis"), tuple) else (),
        tables=tuple(meta.get("tables", ())) if isinstance(meta.get("tables"), tuple) else (),
        methods=tuple(meta.get("methods", ())) if isinstance(meta.get("methods"), tuple) else (),
        limitations=str(meta.get("limitations", "")).strip(),
    )


def load_knowledge_documents(
    knowledge_dir: Path,
    base_dir: Path | None = None,
) -> tuple[list[KnowledgeDocument], list[dict[str, str]]]:
    """Load all documents deterministically, rejecting duplicates and reporting skipped errors."""
    if not knowledge_dir.is_dir():
        raise FileNotFoundError(f"Knowledge base directory not found: {knowledge_dir}")

    candidate_files = sorted(
        p
        for p in knowledge_dir.rglob("*")
        if p.is_file() and p.suffix.lower() in SUPPORTED_EXTENSIONS and p.name != ".gitkeep"
    )
    if not candidate_files:
        raise ValueError(f"No Markdown or text documents found under {knowledge_dir}.")

    docs: list[KnowledgeDocument] = []
    skipped: list[dict[str, str]] = []
    seen_ids: set[str] = set()
    seen_hashes: dict[str, str] = {}

    for path in candidate_files:
        try:
            doc = load_single_document(path, base_dir=base_dir)
            if doc.document_id in seen_ids:
                raise ValueError(f"Duplicate document_id {doc.document_id!r} in {path}.")
            if doc.content_hash in seen_hashes:
                raise ValueError(
                    f"Duplicate document body content matches {seen_hashes[doc.content_hash]!r} in {path}."
                )
            seen_ids.add(doc.document_id)
            seen_hashes[doc.content_hash] = doc.document_id
            docs.append(doc)
        except ValueError as exc:
            skipped.append({"path": str(path), "reason": str(exc)})

    return docs, skipped


def build_knowledge_manifest(
    documents: list[KnowledgeDocument],
    manifest_path: Path,
) -> dict[str, Any]:
    """Generate and persist traceable knowledge manifest with counts, categories, & hashes."""
    categories: dict[str, int] = {}
    for doc in documents:
        categories[doc.category] = categories.get(doc.category, 0) + 1

    manifest = {
        "total_documents": len(documents),
        "categories": dict(sorted(categories.items())),
        "documents": [doc.to_manifest_entry() for doc in documents],
    }
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest
