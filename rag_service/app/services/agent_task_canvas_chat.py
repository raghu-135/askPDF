"""Publish deep-research canvas results into thread chat."""

from __future__ import annotations

from typing import Any

from sqlalchemy.future import select

from app.db import ChatTurnStatus, create_chat_turn
from app.db.connection_sqlmodel import async_session_maker
from app.db.models_sqlmodel import AgentTaskArtifact
from app.db.repositories.message_repo_sqlmodel import MessageRepository
from app.models.canvas_artifact import RESEARCH_CANVAS_ARTIFACT_KIND
from app.services import agent_task_repository as repository
from app.services.agent_task_chat_publish import _index_published_turn


async def ensure_deep_task_canvas_chat_turn(
    *,
    task_id: str,
    agent_run_id: str,
    thread_id: str,
    canvas_id: str,
    title: str,
    summary: str | None,
) -> dict[str, Any] | None:
    """Create a short chat turn pointing at the research canvas, or return the existing one."""

    existing = await MessageRepository().get_turn_by_agent_run_id(thread_id, agent_run_id)
    if existing is not None:
        return {"chat_turn_id": existing.id, "duplicate": True}

    task = await repository.get_task(task_id, thread_id=thread_id)
    if task is None:
        return None

    answer_parts = [str(title or "Research canvas").strip()]
    if summary and str(summary).strip():
        answer_parts.append(str(summary).strip())
    answer = "\n\n".join(part for part in answer_parts if part)
    if not answer:
        answer = str(title or "Research canvas")

    turn = await create_chat_turn(
        thread_id=thread_id,
        question=str(task.objective or "").strip() or "Deep Research result",
        answer=answer,
        status=ChatTurnStatus.COMPLETED.value,
        metadata={
            "published_from_task": True,
            "agent_task_id": task.id,
            "agent_workflow_id": task.workflow_id,
            "research_canvas_id": canvas_id,
        },
        agent_run_id=agent_run_id,
        agent_run_turn_kind="task_canvas_published",
        agent_run_sequence=0,
    )
    config = dict(task.config_json or {})
    await _index_published_turn(
        task=task,
        turn=turn,
        question=str(task.objective or ""),
        answer=answer,
        config=config,
    )
    async with async_session_maker() as session:
        async with session.begin():
            artifact = (
                await session.execute(
                    select(AgentTaskArtifact).where(
                        AgentTaskArtifact.id == canvas_id,
                        AgentTaskArtifact.kind == RESEARCH_CANVAS_ARTIFACT_KIND,
                    )
                )
            ).scalar_one_or_none()
            if artifact is not None and artifact.chat_turn_id is None:
                artifact.chat_turn_id = turn.id
                artifact.task_id = task_id
                session.add(artifact)
    return {"chat_turn_id": turn.id, "duplicate": False}


async def _valid_v2_canvas_head(thread_id: str, canvas_id: str) -> str | None:
    from app.services.canvas_service import CanvasNotFoundError, CanvasService

    service = CanvasService()
    try:
        record = await service.get(thread_id, canvas_id, resolve_current=True)
    except CanvasNotFoundError:
        return None
    spec = record.get("spec") if isinstance(record.get("spec"), dict) else {}
    if str(record.get("status") or "") != "ok" or int(spec.get("schema_version") or 0) != 2:
        return None
    return str(record.get("id") or canvas_id).strip() or None


async def resolve_task_canvas_supersedes_id(thread_id: str, task_id: str) -> str | None:
    from sqlalchemy import desc

    from app.db.models_sqlmodel import AgentTaskTurn

    async with async_session_maker() as session:
        latest_turn = (
            await session.execute(
                select(AgentTaskTurn)
                .where(
                    AgentTaskTurn.task_id == task_id,
                    AgentTaskTurn.canvas_id.is_not(None),
                )
                .order_by(desc(AgentTaskTurn.sequence))
            )
        ).scalar_one_or_none()
        if latest_turn and latest_turn.canvas_id:
            head = await _valid_v2_canvas_head(thread_id, str(latest_turn.canvas_id))
            if head:
                return head
        rows = (
            await session.execute(
                select(AgentTaskArtifact)
                .where(
                    AgentTaskArtifact.thread_id == thread_id,
                    AgentTaskArtifact.task_id == task_id,
                    AgentTaskArtifact.kind == RESEARCH_CANVAS_ARTIFACT_KIND,
                    AgentTaskArtifact.validity == "valid",
                    AgentTaskArtifact.deleted_at.is_(None),
                )
                .order_by(AgentTaskArtifact.created_at.desc())
            )
        ).scalars().all()
    current = await _current_canvas_ids(thread_id)
    for row in rows:
        if row.id not in current:
            continue
        head = await _valid_v2_canvas_head(thread_id, row.id)
        if head:
            return head
    return None


async def _current_canvas_ids(thread_id: str) -> set[str]:
    from app.db.repositories.canvas_repo_sqlmodel import CanvasRepository

    return {item.id for item in await CanvasRepository().list_for_thread(thread_id, current_only=True)}
