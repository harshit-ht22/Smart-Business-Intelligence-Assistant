"""Deterministic, heading-aware, token-safe document chunker (Phase 12)."""

import hashlib
import re
from typing import Callable

from rag.models import KnowledgeChunk, KnowledgeDocument

_HEADING_RE = re.compile(r"^(#{1,4})\s+(.+?)\s*$")


def _estimate_tokens(word_count: int) -> int:
    """Conservative fallback token estimate (~1.35 wordpieces per English word)."""
    return max(1, int(round(word_count * 1.35)))


def _split_markdown_sections(title: str, content: str) -> list[tuple[str, str]]:
    """Split Markdown content into ordered `(section_heading, body_text)` sections."""
    sections: list[tuple[str, str]] = []
    current_heading = title
    buffer: list[str] = []

    for line in content.splitlines():
        match = _HEADING_RE.match(line.strip())
        if match:
            body_text = "\n".join(buffer).strip()
            if body_text:
                sections.append((current_heading, body_text))
            current_heading = match.group(2).strip()
            buffer = []
        else:
            buffer.append(line)

    trailing = "\n".join(buffer).strip()
    if trailing:
        sections.append((current_heading, trailing))

    if not sections and content.strip():
        sections.append((title, content.strip()))
    return sections


def _window_words(
    words: list[str],
    target_words: int,
    overlap_words: int,
) -> list[list[str]]:
    """Slide deterministically over words with strict stride >= 1 and exact final tail inclusion."""
    if len(words) <= target_words:
        return [words]
    stride = max(1, target_words - overlap_words)
    windows: list[list[str]] = []
    start = 0
    while start < len(words):
        end = min(start + target_words, len(words))
        windows.append(words[start:end])
        if end >= len(words):
            break
        start += stride
    return windows


def _coalesce_small_sections(
    sections: list[tuple[str, str]],
    target_words: int,
) -> list[tuple[str, str]]:
    """Merge consecutive short sections inside one doc up to ~target_words preserving order."""
    if not sections:
        return []
    merged: list[tuple[str, str]] = []
    cur_heading, cur_text = sections[0]
    for next_heading, next_text in sections[1:]:
        combined_words = len(cur_text.split()) + len(next_text.split())
        if combined_words <= target_words:
            if next_heading != cur_heading and next_heading not in cur_heading:
                cur_heading = f"{cur_heading} / {next_heading}"
            cur_text = f"{cur_text}\n\n{next_heading}: {next_text}"
        else:
            merged.append((cur_heading, cur_text))
            cur_heading, cur_text = next_heading, next_text
    merged.append((cur_heading, cur_text))
    return merged


def chunk_single_document(
    doc: KnowledgeDocument,
    target_words: int = 145,
    overlap_words: int = 25,
    max_tokens: int = 240,
    token_counter: Callable[[str], int] | None = None,
) -> list[KnowledgeChunk]:
    """Chunk one validated document deterministically along headings without silent truncation."""
    if target_words < 40 or overlap_words < 0 or overlap_words >= target_words:
        raise ValueError(
            f"Invalid chunking config: target_words={target_words}, overlap_words={overlap_words}."
        )
    if max_tokens < 32:
        raise ValueError(f"max_tokens must be >= 32, got {max_tokens}.")

    raw_sections = _split_markdown_sections(doc.title, doc.content)
    sections = _coalesce_small_sections(raw_sections, target_words=target_words)

    raw_pieces: list[tuple[str, str]] = []
    seen_texts: set[str] = set()

    # Merge tiny consecutive sections only when combined size stays well below target_words,
    # keeping headings intact whenever possible.
    for sec_heading, sec_body in sections:
        words = sec_body.split()
        if not words:
            continue
        effective_target = target_words
        while True:
            windows = _window_words(words, target_words=effective_target, overlap_words=overlap_words)
            oversized = False
            built_candidates: list[str] = []
            for w_slice in windows:
                body_piece = " ".join(w_slice)
                prefix = f"[{doc.title} | {sec_heading}] "
                full_text = f"{prefix}{body_piece}".strip()
                t_count = (
                    token_counter(full_text)
                    if token_counter is not None
                    else _estimate_tokens(len(full_text.split()))
                )
                if t_count > max_tokens and effective_target > 40:
                    oversized = True
                    break
                built_candidates.append(full_text)
            if not oversized:
                for txt in built_candidates:
                    norm = " ".join(txt.split())
                    if norm not in seen_texts:
                        seen_texts.add(norm)
                        raw_pieces.append((sec_heading, norm))
                break
            effective_target = max(40, int(effective_target * 0.75))

    total = len(raw_pieces)
    chunks: list[KnowledgeChunk] = []
    for idx, (sec_heading, chunk_text) in enumerate(raw_pieces):
        word_count = len(chunk_text.split())
        tok_count = (
            token_counter(chunk_text) if token_counter is not None else _estimate_tokens(word_count)
        )
        chunks.append(
            KnowledgeChunk(
                chunk_id=f"{doc.document_id}__chunk_{idx:03d}",
                document_id=doc.document_id,
                document_title=doc.title,
                category=doc.category,
                source_type=doc.source_type,
                source_path=doc.source_path,
                section_heading=sec_heading,
                chunk_index=idx,
                total_chunks=total,
                word_count=word_count,
                token_count=tok_count,
                text=chunk_text,
                content_hash=hashlib.sha256(chunk_text.encode("utf-8")).hexdigest(),
            )
        )
    return chunks


def chunk_documents(
    documents: list[KnowledgeDocument],
    target_words: int = 145,
    overlap_words: int = 25,
    max_tokens: int = 240,
    token_counter: Callable[[str], int] | None = None,
) -> list[KnowledgeChunk]:
    """Deterministically chunk an ordered list of documents."""
    all_chunks: list[KnowledgeChunk] = []
    for doc in documents:
        all_chunks.extend(
            chunk_single_document(
                doc,
                target_words=target_words,
                overlap_words=overlap_words,
                max_tokens=max_tokens,
                token_counter=token_counter,
            )
        )
    return all_chunks
