"""research_canvas tool — MDX/TSX canvas authoring with versions."""

from __future__ import annotations

import hashlib
import json
from typing import Any, Literal, Optional

from pydantic import BaseModel, ConfigDict, Field, model_validator

from app.agent.tool_contract import make_tool_error_result, make_tool_result, tool_started
from app.db.repositories.thread_repo_sqlmodel import ThreadRepository
from app.models.canvas_artifact import CanvasCreateRequest
from app.models.canvas_v2 import CanvasAuthoringFormat, CanvasSpecV2
from app.services.agent_task_canvas_chat import (
    ensure_deep_task_canvas_chat_turn,
    resolve_task_canvas_supersedes_id,
)
from app.services.canvas_format_settings import normalize_canvas_format
from app.services.canvas_service import CanvasService, CanvasValidationError
from app.services.canvas_run_citation_catalog import resolve_research_canvas_citation_context
from app.services.canvas_v2_pipeline import apply_str_replace, compile_canvas_v2_source
from app.services.canvas_v2_repair import (
    canvas_repair_model_name,
    regenerate_canvas_mdx_via_llm,
    repair_canvas_source_via_llm,
)
from app.tools.context import ToolInvocationContext
from runtime_protocol.execution_task_context import artifact_task_id_from_extensions
from app.services.canvas_service import resolve_publish_supersedes_id, resolve_quoted_canvas_supersedes_id


class ResearchCanvasRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    operation: Literal["create", "rewrite", "str_replace", "view"]
    canvas_id: Optional[str] = Field(default=None, max_length=64)
    title: Optional[str] = Field(default=None, max_length=160)
    format: Optional[CanvasAuthoringFormat] = None
    source: Optional[str] = None
    old_string: Optional[str] = None
    new_string: Optional[str] = None
    allowed_cite_ids: list[str] = Field(default_factory=list, max_length=200)
    citation_catalog: dict[str, dict[str, Any]] = Field(default_factory=dict)
    supersedes_id: Optional[str] = Field(default=None, max_length=64)
    idempotency_key: Optional[str] = Field(default=None, min_length=8, max_length=128)
    version: Optional[int] = Field(default=None, ge=1)

    @model_validator(mode="after")
    def validate_operation_fields(self) -> "ResearchCanvasRequest":
        op = self.operation
        if op == "create":
            if not self.title or not self.source:
                raise ValueError("create requires title and source")
        elif op == "rewrite":
            if not self.canvas_id or not self.source:
                raise ValueError("rewrite requires canvas_id and source")
        elif op == "str_replace":
            if not self.canvas_id or self.old_string is None or self.new_string is None:
                raise ValueError("str_replace requires canvas_id, old_string, and new_string")
        elif op == "view":
            if not self.canvas_id:
                raise ValueError("view requires canvas_id")
        return self


async def _thread_settings(thread_id: str) -> dict[str, Any]:
    thread = await ThreadRepository().get(thread_id)
    settings = getattr(thread, "settings_json", None) or {}
    return settings if isinstance(settings, dict) else {}


async def _thread_canvas_format(thread_id: str) -> CanvasAuthoringFormat:
    return normalize_canvas_format((await _thread_settings(thread_id)).get("canvas_format"))


async def _load_head_spec(service: CanvasService, thread_id: str, canvas_id: str) -> dict[str, Any]:
    record = await service.get(thread_id, canvas_id, resolve_current=True)
    if record.get("status") != "ok" or not isinstance(record.get("spec"), dict):
        raise CanvasValidationError(record.get("canvas_error", {}).get("message", "canvas not available"))
    return record["spec"]


async def invoke_research_canvas(request: ResearchCanvasRequest, context: ToolInvocationContext):
    started = tool_started()
    tool_name = "research_canvas"
    if not context.thread_id:
        return make_tool_error_result(
            tool_name=tool_name,
            error=ValueError("missing thread"),
            context=context,
            started=started,
            user_message="No thread context found.",
            code="missing_thread",
        )
    thread_id = context.thread_id
    service = CanvasService()

    try:
        canvas_format = request.format or await _thread_canvas_format(thread_id)
        if request.operation == "view":
            spec = await _load_head_spec(service, thread_id, str(request.canvas_id))
            return make_tool_result(
                tool_name=tool_name,
                content=json.dumps(
                    {
                        "canvas_id": request.canvas_id,
                        "title": spec.get("title"),
                        "format": spec.get("format"),
                        "source": spec.get("source"),
                        "schema_version": spec.get("schema_version"),
                    },
                    ensure_ascii=False,
                ),
                context=context,
                started=started,
                artifacts={"canvas": spec},
            )

        source = request.source or ""
        title = request.title or ""
        supersedes_id = request.supersedes_id
        if request.operation in {"rewrite", "str_replace"}:
            head_record = await service.get(thread_id, str(request.canvas_id), resolve_current=True)
            head_status = str(head_record.get("status") or "")
            if head_status != "ok":
                error_code = head_status if head_status in {"invalid_canvas", "unsupported_canvas"} else "unsupported_canvas"
                return make_tool_error_result(
                    tool_name=tool_name,
                    error=ValueError(error_code),
                    context=context,
                    started=started,
                    user_message="Canvas is unsupported or invalid for rewrite.",
                    code=error_code,
                )
            head = head_record.get("spec") if isinstance(head_record.get("spec"), dict) else {}
            if int(head.get("schema_version") or 0) != 2:
                return make_tool_error_result(
                    tool_name=tool_name,
                    error=ValueError("unsupported_canvas"),
                    context=context,
                    started=started,
                    user_message="Canvas is unsupported or invalid for rewrite.",
                    code="unsupported_canvas",
                )
            title = title or str(head.get("title") or head_record.get("title") or "Research canvas")
            canvas_format = normalize_canvas_format(head.get("format") or canvas_format)
            source = str(head.get("source") or "")
            if request.operation == "str_replace":
                source = apply_str_replace(source, old=str(request.old_string), new=str(request.new_string))
            elif request.source:
                source = request.source
            supersedes_id = str(head_record.get("id") or request.canvas_id)

        settings = await _thread_settings(thread_id)
        repair_model = canvas_repair_model_name(settings.get("llm_model"))
        citation_catalog, merged_allowed = await resolve_research_canvas_citation_context(
            run_id=context.run_id,
            thread_id=thread_id,
            request_catalog=request.citation_catalog,
            request_allowed=request.allowed_cite_ids,
        )

        async def _repair(*, format: CanvasAuthoringFormat, source: str, errors: list[str]) -> str | None:
            return await repair_canvas_source_via_llm(
                format=format,
                source=source,
                errors=errors,
                model_name=repair_model,
                allowed_cite_ids=merged_allowed,
            )

        async def _mdx_fallback(*, title: str, tsx_source: str, errors: list[str]) -> str | None:
            return await regenerate_canvas_mdx_via_llm(
                title=title,
                tsx_source=tsx_source,
                errors=errors,
                model_name=repair_model,
                allowed_cite_ids=merged_allowed,
            )

        pipeline = await compile_canvas_v2_source(
            title=title,
            format=canvas_format,
            source=source,
            allowed_cite_ids=merged_allowed,
            citation_catalog=citation_catalog,
            repair_fn=_repair,
            mdx_fallback_fn=_mdx_fallback,
        )
        if pipeline.spec is None:
            return make_tool_error_result(
                tool_name=tool_name,
                error=ValueError(pipeline.error_message or "validation failed"),
                context=context,
                started=started,
                user_message=pipeline.error_message or "Canvas validation failed.",
                code=pipeline.error_code or "invalid_canvas",
            )

        task_id = artifact_task_id_from_extensions(context.extensions, run_id=context.run_id)
        user_question = str((context.extensions or {}).get("user_question") or "")
        if not supersedes_id and request.operation == "create":
            if user_question:
                resolved, _quoted = await resolve_quoted_canvas_supersedes_id(
                    service._canvases,
                    thread_id,
                    user_question,
                )
                supersedes_id = resolved
            if not supersedes_id and task_id:
                supersedes_id = await resolve_task_canvas_supersedes_id(thread_id, task_id)
            if supersedes_id:
                supersedes_id, _more = await resolve_publish_supersedes_id(
                    service._canvases,
                    thread_id,
                    supersedes_id,
                )

        idempotency_key = request.idempotency_key
        if not idempotency_key and context.run_id:
            idempotency_key = f"research_canvas:{context.run_id}:{supersedes_id or 'create'}"

        created = await service.create(
            thread_id,
            CanvasCreateRequest(spec=pipeline.spec, supersedes_id=supersedes_id, idempotency_key=idempotency_key),
            agent_run_id=str(context.run_id).strip() if context.run_id else None,
            task_id=task_id,
        )
        if context.run_id and task_id and created.get("id"):
            await ensure_deep_task_canvas_chat_turn(
                task_id=task_id,
                agent_run_id=str(context.run_id).strip(),
                thread_id=thread_id,
                canvas_id=str(created["id"]),
                title=str(created.get("title") or title),
                summary=None,
            )
        return make_tool_result(
            tool_name=tool_name,
            content=f"Research canvas {created['id']}: {created.get('title') or title}",
            context=context,
            started=started,
            artifacts={"canvas": created, "repaired": pipeline.repaired, "fallback_format": pipeline.fallback_format},
        )
    except CanvasValidationError as exc:
        return make_tool_error_result(
            tool_name=tool_name,
            error=exc,
            context=context,
            started=started,
            user_message=str(exc),
            code="research_canvas_failed",
        )
    except ValueError as exc:
        return make_tool_error_result(
            tool_name=tool_name,
            error=exc,
            context=context,
            started=started,
            user_message=str(exc),
            code="research_canvas_invalid_request",
        )