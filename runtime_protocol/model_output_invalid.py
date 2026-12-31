"""Strict model-output contract violations (retry under MODEL_OUTPUT_MAX_RETRIES)."""

from __future__ import annotations


class ModelOutputInvalid(Exception):
    """Raised when model-visible output fails parsing or contract validation."""

    def __init__(self, message: str) -> None:
        self.message = message
        super().__init__(message)
