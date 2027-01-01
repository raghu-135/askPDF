"""Translate provider structured-output failures into model-output retry errors."""

from __future__ import annotations

from typing import Any, Mapping

from pydantic import ValidationError

from runtime_protocol.model_output_invalid import ModelOutputInvalid


def model_output_invalid_from_validation_error(exc: ValidationError) -> ModelOutputInvalid:
    return ModelOutputInvalid(str(exc))


def raise_if_structured_response_invalid(response: Any) -> None:
    if not isinstance(response, Mapping):
        return
    parsing_error = response.get("parsing_error")
    if parsing_error is None:
        return
    if isinstance(parsing_error, ValidationError):
        raise model_output_invalid_from_validation_error(parsing_error)
    if isinstance(parsing_error, BaseException):
        raise ModelOutputInvalid(str(parsing_error))
    raise ModelOutputInvalid(str(parsing_error))


def reraise_structured_output_validation_error(exc: BaseException) -> None:
    if isinstance(exc, ValidationError):
        raise model_output_invalid_from_validation_error(exc) from exc
    if isinstance(exc, ModelOutputInvalid):
        raise exc
    raise exc
