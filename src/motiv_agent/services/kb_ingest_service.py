"""Knowledge base ingestion service converting JSON/PDF/DOCX/TXT/MD/CSV into chunks."""

from __future__ import annotations

import csv
import io
import json
import re
from datetime import date
from pathlib import Path

from motiv_agent.adapters.document_extractor import (
    extract_docx_text_sync,
    extract_pdf_text_sync,
)
from motiv_agent.domain.schemas import ChunkMetadata, RetrievedChunk

_HEADING_RE = re.compile(r"^\s{0,3}(#{1,4})\s+(.+?)\s*$")


def _slugify_id(raw: str) -> str:
    cleaned = re.sub(r"[^a-zA-Z0-9_]+", "_", raw.strip().lower()).strip("_")
    return cleaned or "doc"


def _split_sections_into_chunks(
    text: str,
    *,
    doc_id: str,
    default_title: str,
    category: str,
    effective_from: str,
    is_active: bool,
    max_chars: int = 1200,
) -> list[RetrievedChunk]:
    lines = text.splitlines()
    sections: list[tuple[str, list[str]]] = []
    cur_title = default_title
    cur_lines: list[str] = []

    for line in lines:
        heading = _HEADING_RE.match(line)
        if heading:
            if any(ln.strip() for ln in cur_lines):
                sections.append((cur_title, cur_lines))
            cur_title = heading.group(2).strip()
            cur_lines = []
        else:
            cur_lines.append(line)

    if any(ln.strip() for ln in cur_lines):
        sections.append((cur_title, cur_lines))

    if not sections and text.strip():
        sections = [(default_title, [text.strip()])]

    chunks: list[RetrievedChunk] = []
    idx = 0
    for sec_title, sec_lines in sections:
        paragraphs = [p.strip() for p in "\n".join(sec_lines).split("\n\n") if p.strip()]
        if not paragraphs:
            continue
        buf = ""
        for para in paragraphs:
            candidate = f"{buf}\n\n{para}".strip() if buf else para
            if len(candidate) <= max_chars:
                buf = candidate
            else:
                if buf:
                    idx += 1
                    chunks.append(
                        _make_chunk(
                            doc_id=doc_id,
                            idx=idx,
                            title=sec_title,
                            text=buf,
                            category=category,
                            effective_from=effective_from,
                            is_active=is_active,
                        )
                    )
                buf = para[:max_chars]
        if buf:
            idx += 1
            chunks.append(
                _make_chunk(
                    doc_id=doc_id,
                    idx=idx,
                    title=sec_title,
                    text=buf,
                    category=category,
                    effective_from=effective_from,
                    is_active=is_active,
                )
            )
    return chunks


def _make_chunk(
    *,
    doc_id: str,
    idx: int,
    title: str,
    text: str,
    category: str,
    effective_from: str,
    is_active: bool,
) -> RetrievedChunk:
    return RetrievedChunk(
        chunk_id=f"kb_{doc_id}_{idx:03d}",
        doc_id=f"doc_{doc_id}",
        title=title,
        text=text,
        contextual_prefix=f"Мобильный оператор Мотив | Раздел: {title} | Все регионы",
        synthetic_questions=[title.lower()],
        metadata=ChunkMetadata(
            category=category,
            effective_date=effective_from,
            effective_from=effective_from,
            is_active=is_active,
        ),
    )


def _decode_text_file(raw_bytes: bytes) -> str:
    for enc in ("utf-8-sig", "utf-8", "cp1251"):
        try:
            return raw_bytes.decode(enc)
        except UnicodeDecodeError:
            continue
    return raw_bytes.decode("utf-8", errors="replace")


def _parse_bool(raw: str | bool | None, default: bool = True) -> bool:
    if raw is None:
        return default
    if isinstance(raw, bool):
        return raw
    norm = str(raw).strip().casefold()
    if norm in ("false", "0", "no", "нет"):
        return False
    if norm in ("true", "1", "yes", "да"):
        return True
    return default


def ingest_kb_file(
    input_path: Path,
    *,
    category: str = "faq",
    effective_from: str | None = None,
    is_active: bool = True,
) -> list[RetrievedChunk]:
    """Convert .json, .pdf, .docx, .txt, .md, or .csv document into RetrievedChunk list."""
    if not input_path.exists():
        raise FileNotFoundError(f"KB source file not found: {input_path}")

    eff = effective_from or date.today().isoformat()
    suffix = input_path.suffix.casefold()
    doc_id = _slugify_id(input_path.stem)
    raw_bytes = input_path.read_bytes()

    if suffix == ".json":
        data = json.loads(_decode_text_file(raw_bytes))
        if not isinstance(data, list):
            raise ValueError("JSON KB input must contain a list of chunk objects.")
        return [RetrievedChunk.model_validate(item) for item in data]

    if suffix == ".csv":
        text = _decode_text_file(raw_bytes)
        delimiter = ";" if text[:2048].count(";") > text[:2048].count(",") else ","
        reader = csv.DictReader(io.StringIO(text), delimiter=delimiter)
        chunks: list[RetrievedChunk] = []
        for idx, row in enumerate(reader, start=1):
            clean_row = {str(k).strip(): (v or "").strip() for k, v in row.items() if k is not None}
            row_text = clean_row.get("text") or clean_row.get("content")
            if not row_text:
                row_text = "; ".join(f"{k}: {v}" for k, v in clean_row.items() if v)
            if not row_text:
                continue
            title = clean_row.get("title") or clean_row.get("name") or f"{input_path.stem} #{idx}"
            row_cat = clean_row.get("category") or category
            row_eff = clean_row.get("effective_from") or clean_row.get("effective_date") or eff
            row_active = _parse_bool(clean_row.get("is_active"), default=is_active)
            chunk_id = clean_row.get("chunk_id") or f"kb_{doc_id}_{idx:03d}"
            row_doc_id = clean_row.get("doc_id") or f"doc_{doc_id}"
            footnotes_raw = clean_row.get("footnotes", "")
            footnotes = (
                [f.strip() for f in footnotes_raw.split("|") if f.strip()]
                if footnotes_raw
                else []
            )
            chunks.append(
                RetrievedChunk(
                    chunk_id=chunk_id,
                    doc_id=row_doc_id,
                    title=title,
                    text=row_text,
                    contextual_prefix=(
                        f"Мобильный оператор Мотив | Раздел: {title} | "
                        f"{clean_row.get('region') or 'Все регионы'}"
                    ),
                    synthetic_questions=[title.lower()],
                    metadata=ChunkMetadata(
                        category=row_cat,
                        tariff=clean_row.get("tariff") or None,
                        region=clean_row.get("region") or None,
                        roaming_country=clean_row.get("roaming_country") or None,
                        effective_date=row_eff,
                        effective_from=row_eff,
                        valid_until=clean_row.get("valid_until") or None,
                        is_active=row_active,
                        footnotes=footnotes,
                    ),
                )
            )
        return chunks

    if suffix == ".pdf":
        extracted = extract_pdf_text_sync(raw_bytes)
        return _split_sections_into_chunks(
            extracted,
            doc_id=doc_id,
            default_title=input_path.stem,
            category=category,
            effective_from=eff,
            is_active=is_active,
        )

    if suffix == ".docx":
        extracted = extract_docx_text_sync(raw_bytes)
        return _split_sections_into_chunks(
            extracted,
            doc_id=doc_id,
            default_title=input_path.stem,
            category=category,
            effective_from=eff,
            is_active=is_active,
        )

    if suffix in (".txt", ".md"):
        extracted = _decode_text_file(raw_bytes)
        return _split_sections_into_chunks(
            extracted,
            doc_id=doc_id,
            default_title=input_path.stem,
            category=category,
            effective_from=eff,
            is_active=is_active,
        )

    raise ValueError(f"Unsupported KB ingest format: {suffix or input_path.name}")


def ingest_kb_to_json(
    *,
    input_path: Path,
    output_path: Path,
    category: str = "faq",
    effective_from: str | None = None,
    is_active: bool = True,
) -> list[RetrievedChunk]:
    """Ingest a document into RetrievedChunk list and write formatted JSON file."""
    chunks = ingest_kb_file(
        input_path,
        category=category,
        effective_from=effective_from,
        is_active=is_active,
    )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    serialized = [c.model_dump() for c in chunks]
    output_path.write_text(
        json.dumps(serialized, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    return chunks
