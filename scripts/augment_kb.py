"""Offline KB augmentation script generating contextual_prefix & synthetic_questions via LLM."""

from __future__ import annotations

import argparse
import asyncio
import json
from collections.abc import Sequence
from pathlib import Path

from motiv_agent.adapters.kb_augmentor import (
    AugmentationGenerator,
    ChunkAugmentation,
    LlmChunkAugmentor,
    augment_chunks,
)
from motiv_agent.config import Settings
from motiv_agent.domain.schemas import RetrievedChunk

__all__ = [
    "AugmentationGenerator",
    "ChunkAugmentation",
    "LlmChunkAugmentor",
    "augment_chunks",
    "main",
    "run_augment_kb",
]


async def run_augment_kb(
    *,
    input_path: Path,
    output_path: Path,
    overwrite: bool = False,
) -> int:
    """Load KB JSON, augment chunks lacking synthetic_questions, and write output JSON."""
    raw_items = json.loads(input_path.read_text(encoding="utf-8"))
    chunks = [RetrievedChunk.model_validate(item) for item in raw_items]

    needs_llm = [c for c in chunks if overwrite or not c.synthetic_questions]
    if needs_llm:
        settings = Settings()
        generator: AugmentationGenerator = LlmChunkAugmentor(settings)
        updated = await augment_chunks(chunks, generator, overwrite=overwrite)
    else:
        updated = list(chunks)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    serialized = [c.model_dump() for c in updated]
    output_path.write_text(
        json.dumps(serialized, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    return len(needs_llm)


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entrypoint for offline knowledge-base augmentation."""
    parser = argparse.ArgumentParser(description="Offline KB Parent-Document augmentation")
    parser.add_argument(
        "--input",
        type=Path,
        default=Path("data/kb_demo.json"),
        help="Input KB JSON file path (default: data/kb_demo.json).",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("data/kb_augmented.json"),
        help="Output augmented KB JSON file path (default: data/kb_augmented.json).",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Regenerate contextual_prefix and synthetic_questions for all chunks.",
    )
    args = parser.parse_args(list(argv) if argv is not None else None)
    count = asyncio.run(
        run_augment_kb(
            input_path=args.input,
            output_path=args.output,
            overwrite=bool(args.overwrite),
        )
    )
    print(f"Saved augmented KB to {args.output} (LLM-generated chunks: {count})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
