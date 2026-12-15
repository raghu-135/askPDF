#!/usr/bin/env python3
"""Extract short text chunks from bundled CC BY PDFs for canvas format benchmark tasks."""
from __future__ import annotations

import json
from pathlib import Path

from pypdf import PdfReader

ROOT = Path(__file__).resolve().parents[3]
BUNDLED = ROOT / "benchmarks" / "fixtures" / "bundled"
OUT = Path(__file__).resolve().parent

FILES = [
    ("plos-biology-0020391.pdf", "plos_bio"),
    ("plos-medicine-0030399.pdf", "plos_med"),
    ("ir-trec-covid-bundle-01.pdf", "covid_ir"),
    ("plos-pone-0001208.pdf", "plos_pone"),
]


def normalize(text: str) -> str:
    return " ".join((text or "").split())


def main() -> None:
    chunks: list[dict] = []
    for fname, prefix in FILES:
        path = BUNDLED / fname
        reader = PdfReader(str(path))
        for page_idx in range(min(2, len(reader.pages))):
            text = normalize(reader.pages[page_idx].extract_text() or "")
            if len(text) < 100:
                continue
            chunks.append(
                {
                    "id": f"src_{prefix}_p{page_idx + 1}",
                    "file": fname,
                    "page": page_idx + 1,
                    "text": text[:1400],
                }
            )
    OUT.joinpath("chunks.json").write_text(json.dumps(chunks, indent=2), encoding="utf-8")
    print(f"Wrote {len(chunks)} chunks to corpus/chunks.json")


if __name__ == "__main__":
    main()