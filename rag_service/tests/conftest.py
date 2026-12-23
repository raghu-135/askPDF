"""
conftest.py - Pytest configuration and fixtures for database tests.

This module provides shared fixtures for PostgreSQL database testing,
including connection management, session handling, and test data.
"""

import os
import sys
import asyncio
import json
import uuid
from pathlib import Path
from typing import AsyncGenerator, Generator
from datetime import datetime
from urllib.parse import urlsplit, urlunsplit

# Hermes tests live in the control-plane image (`/app/tests`) but import the
# sibling `hermes_runtime` package from the repository root. CI also invokes
# pytest with `--entrypoint pytest`, which bypasses scripts/run_tests.py's
# PYTHONPATH. Keep the mounted repo on sys.path before those modules load.
_REPO_CANDIDATES = (
    Path(os.environ.get("ASKPDF_REPO_DIR", "/workspace")),
    Path(__file__).resolve().parents[2],
)
for _repo_root in _REPO_CANDIDATES:
    if (_repo_root / "hermes_runtime").is_dir():
        _repo_path = str(_repo_root)
        if _repo_path not in sys.path:
            sys.path.insert(0, _repo_path)
        break

import asyncpg
import pytest
import pytest_asyncio
from faker import Faker
from sqlalchemy.ext.asyncio import (
    AsyncSession,
    async_sessionmaker,
    create_async_engine,
)
from sqlalchemy.pool import NullPool
from sqlmodel import SQLModel
from httpx import ASGITransport, AsyncClient


os.environ.setdefault("HERMES_API_TOKEN", "test-hermes-api-token-32-characters")
os.environ.setdefault("HERMES_RUNTIME_TOKEN", "test-hermes-runtime-token-32-characters")
os.environ.setdefault("MCP_EXECUTION_CONTEXT_SECRET", "test-mcp-execution-context-secret-32-characters")
os.environ.setdefault("HERMES_MODEL_CONTEXT_LENGTH", "64000")
os.environ.setdefault("ASKPDF_ADMIN_TOKEN", "test-control-plane-token-32-characters")
os.environ.setdefault("ASKPDF_CORS_ORIGINS", "http://localhost:3000")
os.environ.setdefault("ASKPDF_MCP_URL", "http://127.0.0.1:8000/internal/mcp/")
os.environ.setdefault("ASKPDF_MCP_HEALTH_URL", "http://127.0.0.1:8000/health")
os.environ.setdefault("POSTGRES_POOL_SIZE", "5")
os.environ.setdefault("POSTGRES_MAX_OVERFLOW", "10")
os.environ.setdefault("LLM_API_URL", "http://127.0.0.1:1234/v1")
# Control-plane pytest invokes first-party tools in-process. CI copies
# `.env.ci` into the test runner, and that file uses loopback HTTP against
# `rag-service`, which is not part of the `test` Compose profile.
os.environ["MCP_TRANSPORT"] = "in_process"
os.environ.setdefault("MCP_LOOPBACK_URL", "http://127.0.0.1:8000/internal/mcp/")
for _budget_name, _budget_value in {
    "DEEP_AGENT_MAX_MODEL_CALLS": "10000",
    "DEEP_AGENT_MAX_MODEL_TOKENS": "500000",
    "DEEP_AGENT_MAX_TOOL_CALLS": "100",
    "DEEP_AGENT_MAX_ACTIVE_RUNTIME_MS": "7200000",
    "DEEP_AGENT_MAX_DURATION_MS": "7200000",
    "DEEP_AGENT_MAX_OUTPUT_CHARS": "500000",
    "DEEP_AGENT_MAX_EVENT_COUNT": "100000",
    "DEEP_AGENT_LANGGRAPH_MAX_MODEL_CALLS": "10000",
    "DEEP_AGENT_LANGGRAPH_MAX_MODEL_TOKENS": "500000",
    "DEEP_AGENT_LANGGRAPH_MAX_TOOL_CALLS": "100",
    "DEEP_AGENT_LANGGRAPH_MAX_ACTIVE_RUNTIME_MS": "7200000",
    "DEEP_AGENT_HERMES_MAX_MODEL_CALLS": "10000",
    "DEEP_AGENT_HERMES_MAX_MODEL_TOKENS": "500000",
    "DEEP_AGENT_HERMES_MAX_TOOL_CALLS": "100",
    "DEEP_AGENT_HERMES_MAX_ACTIVE_RUNTIME_MS": "7200000",
}.items():
    os.environ.setdefault(_budget_name, _budget_value)

AUTO_LIMIT_TEST_ENV = {
    "AUTO_MAX_TOTAL_VISITS": "12",
    "AUTO_MAX_INTERRUPTS_PER_RUN": "4",
    "AUTO_MAX_DELEGATES_PER_TURN": "1",
    "AUTO_REQUIRE_PLAN_APPROVAL_ON_COMPLEX": "false",
    "AUTO_REQUIRE_PLAN_APPROVAL_ALL": "false",
}
for _auto_name, _auto_value in AUTO_LIMIT_TEST_ENV.items():
    os.environ.setdefault(_auto_name, _auto_value)


@pytest.fixture(autouse=True)
def _auto_limit_test_env(monkeypatch):
    """Keep AUTO_* defaults stable across tests that temporarily clear env vars."""
    for name, value in AUTO_LIMIT_TEST_ENV.items():
        monkeypatch.setenv(name, value)

from app.db.models_sqlmodel import (
    Project, Thread, File, ThreadFile,
    ChatTurn, ProcessStatus, MessageRole, AgentRuntimeOperation
)


collect_ignore = [
    "test_modular_visualization.py",
    "test_parsing_service.py",
]

_test_inventory_path = Path(__file__).with_name("test_inventory.json")
try:
    _test_inventory = json.loads(_test_inventory_path.read_text())
    for _excluded_test in (_test_inventory.get("excluded") or {}):
        if _excluded_test not in collect_ignore:
            collect_ignore.append(_excluded_test)
except (OSError, json.JSONDecodeError) as exc:
    raise RuntimeError(f"Unable to load test inventory: {_test_inventory_path}") from exc


_askpdf_completed_test_calls = 0


def pytest_configure(config: pytest.Config) -> None:
    """Initialize the opt-in proof-suite execution counter."""
    global _askpdf_completed_test_calls
    _askpdf_completed_test_calls = 0


def pytest_runtest_logreport(report: pytest.TestReport) -> None:
    """Count tests that reached and completed their call phase."""
    global _askpdf_completed_test_calls
    if report.when == "call" and not report.skipped:
        _askpdf_completed_test_calls += 1


def pytest_sessionfinish(session: pytest.Session, exitstatus: int) -> None:
    """Fail an explicitly guarded proof suite when every collected test skipped."""
    enabled = os.getenv("ASKPDF_FAIL_IF_ALL_SKIPPED", "").lower() in {
        "1",
        "true",
        "yes",
        "on",
    }
    completed = _askpdf_completed_test_calls
    if enabled and session.testscollected > 0 and completed == 0 and exitstatus == 0:
        reporter = session.config.pluginmanager.get_plugin("terminalreporter")
        if reporter is not None:
            reporter.write_sep("=", "proof suite failed: every collected test was skipped")
        session.exitstatus = pytest.ExitCode.TESTS_FAILED


# Faker instance for generating test data
fake = Faker()


@pytest.fixture(scope="session")
def test_database_url() -> str:
    """
    Get the test database URL from environment or use default with random database name.
    
    In Docker: Use the postgres service
    Locally: Use localhost postgres
    """
    test_url = os.getenv("TEST_DATABASE_URL")
    if test_url:
        # The Docker test runner creates an isolated database before pytest.
        # Direct pytest invocations (for example, `docker compose run
        # rag-service pytest ...`) do not go through that runner, so make the
        # configured test database available here as well.  This is limited to
        # TEST_DATABASE_URL and never touches the application DATABASE_URL.
        asyncio.run(_ensure_test_database(test_url))
        return test_url
    
    # Otherwise, generate a random database name for local testing
    base_url = "postgresql+asyncpg://postgres:postgres@localhost:5432"
    random_db_name = f"test_askpdf_{uuid.uuid4().hex[:12]}"
    test_url = f"{base_url}/{random_db_name}"
    asyncio.run(_ensure_test_database(test_url))
    return test_url


def _admin_database_url(database_url: str) -> tuple[str, str]:
    normalized = database_url.replace("postgresql+asyncpg://", "postgresql://", 1)
    parts = urlsplit(normalized)
    database_name = parts.path.lstrip("/")
    if not database_name:
        raise RuntimeError(f"TEST_DATABASE_URL must include a database name: {database_url}")
    admin_url = urlunsplit((parts.scheme, parts.netloc, "/postgres", parts.query, parts.fragment))
    return admin_url, database_name


async def _ensure_test_database(database_url: str) -> None:
    """Create TEST_DATABASE_URL's database when a direct pytest run needs it.

    `scripts/run_tests.py` owns isolated database lifecycle in Docker.  This
    fallback only creates a missing named database and intentionally does not
    drop it, because a direct invocation may reuse the Compose PostgreSQL
    service across multiple test commands.
    """
    admin_url, database_name = _admin_database_url(database_url)
    conn = await asyncpg.connect(admin_url, timeout=10)
    try:
        exists = await conn.fetchval(
            "SELECT 1 FROM pg_database WHERE datname = $1",
            database_name,
        )
        if exists:
            return
        try:
            await conn.execute(f'CREATE DATABASE "{database_name.replace(chr(34), chr(34) * 2)}"')
        except asyncpg.exceptions.DuplicateDatabaseError:
            # Another test process may have created it between the check and
            # CREATE DATABASE.  It is safe to continue in that case.
            return
    finally:
        await conn.close()


def _build_test_engine(test_database_url: str):
    return create_async_engine(
        test_database_url,
        poolclass=NullPool,
        echo=False,
        future=True
    )


async def _create_test_schema(engine):
    async with engine.begin() as conn:
        await conn.run_sync(SQLModel.metadata.create_all)


async def _drain_test_loop_tasks() -> None:
    """Allow already-scheduled cleanup callbacks to finish.

    Do not cancel arbitrary tasks here.  A blanket cancellation can interrupt
    an asyncpg command while it is scheduling its own cancellation coroutine,
    which is then destroyed with ``Connection._cancel`` still unawaited.
    Application-owned tasks must be cancelled and awaited by their owning
    lifespan/fixture before this helper runs.
    """
    current = asyncio.current_task()
    for _ in range(6):
        pending = [task for task in asyncio.all_tasks() if task is not current and not task.done()]
        if not pending:
            return
        await asyncio.sleep(0)


async def _drop_test_schema(engine):
    # Do not call SQLAlchemy's process-global close_all_sessions() here.  The
    # sync TestClient runs on its AnyIO portal loop, while other pytest
    # fixtures may have created sessions on their own loop; the global session
    # registry can therefore attempt to close a transaction from the wrong
    # loop and raise IllegalStateChangeError.  Application repositories own
    # their sessions with async context managers, and the TestClient lifespan
    # has already stopped MCP/workflow tasks before this teardown runs.
    # asyncpg schedules connection-cancel work as a task. Give the owning
    # portal loop a few turns after application/MCP shutdown to run that task
    # before DDL and engine disposal close its loop.
    for _ in range(3):
        await asyncio.sleep(0)
    await _drain_test_loop_tasks()
    async with engine.begin() as conn:
        await conn.run_sync(SQLModel.metadata.drop_all)
    for _ in range(3):
        await asyncio.sleep(0)
    await engine.dispose()
    # asyncpg may schedule connection-cancellation cleanup from the dispose
    # itself. Drain the owning loop after disposal, not only before DDL.
    await _drain_test_loop_tasks()


def _build_session_maker(engine):
    return async_sessionmaker(
        engine,
        class_=AsyncSession,
        expire_on_commit=False,
        autocommit=False,
        autoflush=False
    )


def _patch_app_session_makers(monkeypatch, session_maker):
    from app.db import connection_sqlmodel
    from app.db.repositories import (
        file_repo_sqlmodel,
        memory_repo_sqlmodel,
        message_repo_sqlmodel,
        project_repo_sqlmodel,
        project_file_repo_sqlmodel,
        stats_repo_sqlmodel,
        thread_file_repo_sqlmodel,
        thread_repo_sqlmodel,
        canvas_repo_sqlmodel,
    )
    from app.services import (
        agent_task_canvas_chat,
        agent_task_chat_publish,
        agent_task_repository,
        agent_task_research_canvases,
        agent_task_runtime_projection,
        embedding_materialization_service,
        effective_memory_service,
        memory_manager_engine,
        memory_manager_service,
        memory_representation_service,
        memory_service,
        memory_tool_service,
        memory_workspace_service,
        project_lifecycle_service,
        thread_management_service,
        tool_approval,
    )
    from app.product_orchestration import (
        chat_cancellation,
        repository as agent_workflow_repository,
    )

    for module in (
        connection_sqlmodel,
        file_repo_sqlmodel,
        memory_repo_sqlmodel,
        message_repo_sqlmodel,
        project_repo_sqlmodel,
        project_file_repo_sqlmodel,
        stats_repo_sqlmodel,
        thread_file_repo_sqlmodel,
        thread_repo_sqlmodel,
        canvas_repo_sqlmodel,
        thread_management_service,
        effective_memory_service,
        memory_manager_engine,
        memory_manager_service,
        memory_representation_service,
        memory_service,
        memory_tool_service,
        memory_workspace_service,
        project_lifecycle_service,
        embedding_materialization_service,
        agent_workflow_repository,
        chat_cancellation,
        agent_task_repository,
        agent_task_research_canvases,
        agent_task_runtime_projection,
        agent_task_chat_publish,
        agent_task_canvas_chat,
        tool_approval,
    ):
        monkeypatch.setattr(module, "async_session_maker", session_maker)

    # Rebuild repository singletons so endpoint tests cannot reuse app-DB sessions.
    import app.db as db_api

    for attr in ("_thread_repo", "_file_repo", "_message_repo", "_thread_file_repo", "_stats_repo", "_agent_workflow_repo", "_project_repo", "_project_file_repo", "_memory_repo"):
        monkeypatch.setattr(db_api, attr, None)


def _patch_fake_langgraph_runtime(monkeypatch, fake_adapter, *, extra_adapters=None) -> None:
    """Route both runtime registry and LangGraph builder calls through one fake HTTP adapter."""

    from app.runtime import builder_registry as builder_registry_module
    from app.runtime import registry as registry_module
    from app.runtime.builder_registry import BuilderRegistry
    from app.runtime.hermes_builder import HermesBuilderProvider
    from app.runtime.langgraph_builder import LangGraphBuilderProvider
    from app.runtime.registry import RuntimeRegistry

    registered = [fake_adapter, *(extra_adapters or [])]
    monkeypatch.setattr(
        registry_module,
        "_registry",
        RuntimeRegistry(adapters=registered),
    )
    monkeypatch.setattr(
        builder_registry_module,
        "_registry",
        BuilderRegistry(
            providers=[
                LangGraphBuilderProvider(adapter=fake_adapter),
                HermesBuilderProvider(),
            ]
        ),
    )


def _patch_main_background_workers(monkeypatch, main_module) -> None:
    """Keep API tests from starting DB-backed background loops on the app loop."""

    async def idle_background_worker(stop_event, **_kwargs):
        await stop_event.wait()

    monkeypatch.setattr(main_module, "run_task_worker", idle_background_worker)
    monkeypatch.setattr(main_module, "conversion_job_worker", idle_background_worker)
    monkeypatch.setattr(main_module, "embedding_job_worker", idle_background_worker)
    monkeypatch.setattr(main_module, "_memory_maintenance_loop", idle_background_worker)
    monkeypatch.setattr(main_module, "_runtime_readiness_loop", idle_background_worker)


@pytest.fixture(scope="function")
def api_client(test_database_url, monkeypatch) -> Generator:
    """Create a sync FastAPI test client wired to the isolated test database."""
    from fastapi.testclient import TestClient
    from app.runtime.http_adapter import HttpLangGraphRuntimeAdapter
    from tests.support.fake_runtime import FakeRuntimeServer

    engine = _build_test_engine(test_database_url)
    session_maker = _build_session_maker(engine)
    _patch_app_session_makers(monkeypatch, session_maker)

    # Product API tests must exercise the external adapter boundary without
    # depending on a separately deployed runtime.  This is an explicit HTTP
    # test double, never a production registry fallback.
    fake_runtime = FakeRuntimeServer()
    fake_hermes_runtime = FakeRuntimeServer()
    monkeypatch.setenv("LANGGRAPH_RUNTIME_URL", "http://fake-langgraph-runtime")
    monkeypatch.setenv("LANGGRAPH_RUNTIME_TOKEN", "test-langgraph-runtime-token-32-characters")
    monkeypatch.setenv("HERMES_RUNTIME_URL", "http://fake-hermes-runtime")
    hermes_profiles = {
        value.strip()
        for value in os.environ.get("COMPOSE_PROFILES", "").split(",")
        if value.strip()
    }
    hermes_profiles.add("hermes")
    monkeypatch.setenv("COMPOSE_PROFILES", ",".join(sorted(hermes_profiles)))
    fake_adapter = HttpLangGraphRuntimeAdapter(
        base_url="http://fake-langgraph-runtime",
        client=fake_runtime.client(),
    )
    from app.runtime.hermes_adapter import HermesRuntimeAdapter

    hermes_adapter = HermesRuntimeAdapter(
        base_url="http://fake-hermes-runtime",
        client=fake_hermes_runtime.client(),
    )
    _patch_fake_langgraph_runtime(monkeypatch, fake_adapter, extra_adapters=[hermes_adapter])

    import main as main_module

    _patch_main_background_workers(monkeypatch, main_module)
    # The isolated fixture owns test schema creation. Production startup must
    # not call SQLModel.metadata.create_all; migrations are the schema authority.
    asyncio.run(_create_test_schema(engine))
    # The synchronous fixture creates the schema before Starlette starts its
    # AnyIO portal. Dispose the schema-creation loop's connections before the
    # same engine is used by the portal loop; otherwise asyncpg can retain a
    # loop-bound cancellation task until the next unrelated test.
    asyncio.run(engine.dispose())
    app = main_module.app

    try:
        with TestClient(app) as test_client:
            test_client.headers.update({"Authorization": f"Bearer {os.environ['ASKPDF_ADMIN_TOKEN']}"})
            yield test_client
            test_client.portal.call(_drop_test_schema, engine)
    finally:
        app.dependency_overrides.clear()


@pytest_asyncio.fixture(scope="function")
async def async_api_client(test_session_maker, monkeypatch) -> AsyncGenerator[AsyncClient, None]:
    """Create an async FastAPI test client on the same DB as ``test_session_maker``."""
    from app.runtime.http_adapter import HttpLangGraphRuntimeAdapter
    from tests.support.fake_runtime import FakeRuntimeServer

    fake_runtime = FakeRuntimeServer()
    fake_hermes_runtime = FakeRuntimeServer()
    monkeypatch.setenv("LANGGRAPH_RUNTIME_URL", "http://fake-langgraph-runtime")
    monkeypatch.setenv("LANGGRAPH_RUNTIME_TOKEN", "test-langgraph-runtime-token-32-characters")
    monkeypatch.setenv("HERMES_RUNTIME_URL", "http://fake-hermes-runtime")
    hermes_profiles = {
        value.strip()
        for value in os.environ.get("COMPOSE_PROFILES", "").split(",")
        if value.strip()
    }
    hermes_profiles.add("hermes")
    monkeypatch.setenv("COMPOSE_PROFILES", ",".join(sorted(hermes_profiles)))
    fake_adapter = HttpLangGraphRuntimeAdapter(
        base_url="http://fake-langgraph-runtime",
        client=fake_runtime.client(),
    )
    from app.runtime.hermes_adapter import HermesRuntimeAdapter

    hermes_adapter = HermesRuntimeAdapter(
        base_url="http://fake-hermes-runtime",
        client=fake_hermes_runtime.client(),
    )
    _patch_fake_langgraph_runtime(monkeypatch, fake_adapter, extra_adapters=[hermes_adapter])

    import main as main_module

    _patch_main_background_workers(monkeypatch, main_module)
    app = main_module.app

    try:
        async with AsyncClient(
            transport=ASGITransport(app=app),
            base_url="http://test",
            headers={"Authorization": f"Bearer {os.environ['ASKPDF_ADMIN_TOKEN']}"},
        ) as client:
            yield client
    finally:
        app.dependency_overrides.clear()
        await _drain_test_loop_tasks()


@pytest_asyncio.fixture(scope="function")
async def engine(test_database_url: str):
    """
    Create a test database engine.
    
    This fixture is function-scoped to create tables for each test.
    Uses NullPool to avoid connection conflicts between concurrent tests.
    """
    
    engine = _build_test_engine(test_database_url)
    
    # Create all tables
    async with engine.begin() as conn:
        await conn.run_sync(SQLModel.metadata.create_all)
    
    yield engine

    # Sessions are owned and closed by their async context managers.  Do not
    # call SQLAlchemy's process-global close_all_sessions() here: pytest-
    # asyncio creates a new loop per test, so the global registry can retain
    # loop-bound sessions and schedule asyncpg cancellation work on a loop
    # that is already being torn down.
    for _ in range(3):
        await asyncio.sleep(0)
    await _drain_test_loop_tasks()

    # Drop all tables after test
    for _ in range(3):
        await asyncio.sleep(0)
    async with engine.begin() as conn:
        await conn.run_sync(SQLModel.metadata.drop_all)
    for _ in range(3):
        await asyncio.sleep(0)
    
    await engine.dispose()
    await _drain_test_loop_tasks()


@pytest_asyncio.fixture(scope="function")
async def test_session_maker(engine, monkeypatch):
    """Bind every application repository and service to the current test loop."""

    session_maker = _build_session_maker(engine)
    _patch_app_session_makers(monkeypatch, session_maker)
    return session_maker


@pytest_asyncio.fixture(scope="function")
async def session(engine) -> AsyncGenerator[AsyncSession, None]:
    """
    Create a test database session with transaction rollback.
    
    Each test gets a clean session that rolls back at the end,
    ensuring tests don't affect each other.
    """
    
    async_session = async_sessionmaker(
        engine,
        class_=AsyncSession,
        expire_on_commit=False,
        autocommit=False,
        autoflush=False
    )
    
    session = async_session()
    try:
        await session.begin()
        yield session
    finally:
        # Close explicitly on the fixture's owning loop.  Relying only on the
        # async context manager during generator teardown can leave an
        # asyncpg cancellation task behind when pytest is rotating loops.
        if session.in_transaction():
            await session.rollback()
        await session.close()


# Test data fixtures for Thread model
@pytest.fixture
def thread_data():
    """Generate sample thread data."""
    return {
        "name": fake.sentence(nb_words=4),
        "embedding_model": "BAAI/bge-m3",
        "settings": {"replans": 10, "token_budget": 8192}
    }


@pytest_asyncio.fixture
async def sample_thread(session, thread_data):
    """Create a sample thread in the database."""
    
    import uuid
    project = Project(
        id=str(uuid.uuid4()),
        name="Sample Project",
        embedding_model=thread_data["embedding_model"],
    )
    session.add(project)
    thread = Thread(
        id=str(uuid.uuid4()),
        name=thread_data["name"],
        project_id=project.id,
        embedding_model=thread_data["embedding_model"],
        settings=thread_data["settings"],
        created_at=datetime.utcnow()
    )
    session.add(thread)
    await session.commit()
    await session.refresh(thread)
    return thread


@pytest_asyncio.fixture
async def test_model_project(session):
    """Create the project required by tests that use the synthetic test model."""

    project = Project(
        id=str(uuid.uuid4()),
        name="Test Model Project",
        embedding_model="test-model",
    )
    session.add(project)
    await session.commit()
    await session.refresh(project)
    return project


# Test data fixtures for File model
@pytest.fixture
def file_data():
    """Generate sample file data."""
    return {
        "file_hash": fake.sha256(),
        "file_name": f"{fake.word()}.pdf",
        "file_path": f"/data/{fake.word()}.pdf",
        "source_type": "pdf"
    }


@pytest_asyncio.fixture
async def sample_file(session, file_data):
    """Create a sample file in the database."""
    
    file = File(**file_data)
    session.add(file)
    await session.commit()
    await session.refresh(file)
    return file


# Test data fixtures for ChatTurn-backed message compatibility
@pytest.fixture
def message_data(sample_thread):
    """Generate sample chat turn data."""
    return {
        "thread_id": sample_thread.id,
        "role": MessageRole.USER,
        "content": fake.paragraph(nb_sentences=3),
        "context_compact": fake.sentence(),
        "reasoning": None,
        "reasoning_available": False,
        "reasoning_format": "none",
        "web_sources": []
    }


@pytest_asyncio.fixture
async def sample_message(session, message_data):
    """Create a sample chat turn in the database."""
    
    import uuid
    message = ChatTurn(
        id=str(uuid.uuid4()),
        thread_id=message_data["thread_id"],
        status="completed",
        payload={
            "question": message_data["content"],
            "rewritten_question": message_data["context_compact"],
            "answer": None,
            "reasoning": message_data["reasoning"],
            "reasoning_available": message_data["reasoning_available"],
            "reasoning_format": message_data["reasoning_format"],
            "web_sources": message_data["web_sources"],
            "metadata": {},
        },
        created_at=datetime.utcnow()
    )
    session.add(message)
    await session.commit()
    await session.refresh(message)
    return message


# Test data fixtures for ThreadFile association
@pytest_asyncio.fixture
async def sample_thread_file(session, sample_thread, sample_file):
    """Create a sample thread-file association."""
    
    thread_file = ThreadFile(
        thread_id=sample_thread.id,
        file_hash=sample_file.file_hash,
        added_at=datetime.utcnow()
    )
    session.add(thread_file)
    await session.commit()
    await session.refresh(thread_file)
    return thread_file


@pytest.fixture
def annotation_data():
    """Generate sample annotation data."""
    return {
        "annotations": [
            {
                "page": 1,
                "bbox": [100, 200, 300, 400],
                "text": fake.sentence(),
                "label": "important"
            }
        ]
    }


@pytest_asyncio.fixture
async def sample_annotation(session, sample_thread, sample_file, annotation_data):
    """Create a sample thread-file association with annotations."""
    annotation = ThreadFile(
        thread_id=sample_thread.id,
        file_hash=sample_file.file_hash,
        added_at=datetime.utcnow(),
        annotations=annotation_data["annotations"],
        annotations_updated_at=datetime.utcnow()
    )
    session.add(annotation)
    await session.commit()
    await session.refresh(annotation)
    return annotation


# Test data fixtures for thread stats fields
@pytest_asyncio.fixture
async def sample_thread_stats(session, sample_thread):
    """Populate sample thread stats fields."""
    sample_thread.total_qa_pairs = 5
    sample_thread.total_qa_chars = 1000
    sample_thread.avg_qa_chars = 200.0
    sample_thread.last_qa_at = datetime.utcnow()
    sample_thread.documents_meta = {}
    sample_thread.stats_last_updated_at = datetime.utcnow()
    session.add(sample_thread)
    await session.commit()
    await session.refresh(sample_thread)
    return sample_thread


# Fixture for multiple threads
@pytest_asyncio.fixture
async def multiple_threads(session, thread_data):
    """Create multiple sample threads."""
    
    import uuid
    project = Project(
        id=str(uuid.uuid4()),
        name="Multiple Threads Project",
        embedding_model=thread_data["embedding_model"],
    )
    session.add(project)
    threads = []
    for i in range(3):
        thread = Thread(
            id=str(uuid.uuid4()),
            name=f"{thread_data['name']} {i}",
            project_id=project.id,
            embedding_model=thread_data["embedding_model"],
            settings=thread_data["settings"],
            created_at=datetime.utcnow()
        )
        session.add(thread)
        threads.append(thread)
    
    await session.commit()
    for thread in threads:
        await session.refresh(thread)
    
    return threads


# Fixture for multiple chat turns
@pytest_asyncio.fixture
async def multiple_messages(session, sample_thread):
    """Create multiple sample chat turns in a thread."""
    
    import uuid
    messages = []
    for i in range(5):
        role = MessageRole.USER if i % 2 == 0 else MessageRole.ASSISTANT
        is_user = role == MessageRole.USER
        message = ChatTurn(
            id=str(uuid.uuid4()),
            thread_id=sample_thread.id,
            status="completed",
            payload={
                "question": fake.paragraph(nb_sentences=2) if is_user else "",
                "answer": fake.paragraph(nb_sentences=2) if not is_user else None,
                "metadata": {},
            },
            created_at=datetime.utcnow()
        )
        session.add(message)
        messages.append(message)
    
    await session.commit()
    for message in messages:
        await session.refresh(message)
    
    return messages


# Fixture for file status JSON
@pytest.fixture
def file_status_data():
    """Generate sample file status data."""
    return {
        "parsing": {
            "status": ProcessStatus.COMPLETED.value,
            "started_at": datetime.utcnow().isoformat(),
            "finished_at": datetime.utcnow().isoformat()
        },
        "indexing": {
            "status": ProcessStatus.COMPLETED.value,
            "chunk_count": 100,
            "total_chars": 50000
        }
    }


# Fixture for parsed sentences JSON
@pytest.fixture
def parsed_sentences_data():
    """Generate sample parsed sentences data."""
    return {
        "sentences": [
            {
                "id": "1",
                "text": fake.sentence(),
                "page": 1,
                "bbox": [0, 0, 100, 20]
            }
        ]
    }
