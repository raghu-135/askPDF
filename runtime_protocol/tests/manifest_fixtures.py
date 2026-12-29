"""Persist-shaped task evidence manifests for regression tests (not used in production)."""

from __future__ import annotations


def persist_shaped_search_manifest(
    *,
    file_hash: str,
    artifact_id: str = "runtime:deadbeefcafe",
    chunk_id: str = "c-1",
    file_name: str = "zephyr.pdf",
) -> list[dict]:
    return [
        {
            "id": artifact_id,
            "kind": "tool_output",
            "sha256": "abc",
            "byte_size": 128,
            "provenance": {"tool_name": "search_knowledge", "profile_id": "document_researcher"},
            "source_refs": {
                "sources": [
                    {
                        "source_id": f"src_{file_hash}",
                        "file_hash": file_hash,
                        "file_name": file_name,
                        "chunk_id": chunk_id,
                    },
                ],
            },
        },
    ]