import json
import uuid

import pytest
import pytest_asyncio

from app.db.models_sqlmodel import AgentTaskArtifact
from app.models.canvas_artifact import RESEARCH_CANVAS_ARTIFACT_KIND, RESEARCH_CANVAS_MEDIA_TYPE
from app.services.content_store import get_content_store, thread_artifact_content_key


@pytest.mark.asyncio
async def test_get_canvas_returns_typed_invalid_payload(async_api_client, sample_thread, test_session_maker):
    thread_id = sample_thread.id
    canvas_id = str(uuid.uuid4())
    body = json.dumps({"schema_version": 1, "title": "Legacy", "sections": []}).encode("utf-8")
    store = get_content_store()
    object_key = thread_artifact_content_key(thread_id, canvas_id)
    await store.put(object_key, body)

    async with test_session_maker() as session:
        async with session.begin():
            session.add(
                AgentTaskArtifact(
                    id=canvas_id,
                    thread_id=thread_id,
                    ownership_key="thread",
                    kind=RESEARCH_CANVAS_ARTIFACT_KIND,
                    media_type=RESEARCH_CANVAS_MEDIA_TYPE,
                    object_key=object_key,
                    byte_size=len(body),
                    sha256="0" * 64,
                    summary_json={"title": "Broken"},
                )
            )

    client = async_api_client
    response = await client.get(f"/api/threads/{thread_id}/canvases/{canvas_id}")
    assert response.status_code == 200, response.text
    payload = response.json()
    assert payload["status"] == "unsupported_canvas"
    assert payload["spec"] is None
    assert payload["canvas_error"]["code"] == "unsupported_canvas"