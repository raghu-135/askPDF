#!/usr/bin/env bash
# Build the production rag-service image and verify required offline imports (projection + spaCy).
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
IMAGE="${ASKPDF_RAG_IMAGE_SMOKE_TAG:-askpdf-rag-service-smoke:local}"

if [ "${ASKPDF_SKIP_RUNTIME_COMPOSE_BUILD:-}" = "1" ] && docker image inspect "${IMAGE}" >/dev/null 2>&1; then
  echo "Using existing rag-service image for smoke: ${IMAGE}"
else
  echo "Building rag-service image: ${IMAGE}"
  docker build -f "${ROOT}/rag_service/Dockerfile" \
    --build-arg "DOWNLOAD_LOCAL_MODELS=false" \
    -t "${IMAGE}" "${ROOT}"
fi

ENV_FILE_ARGS=()
if [ -f "${ROOT}/.env" ]; then
  ENV_FILE_ARGS=(--env-file "${ROOT}/.env")
elif [ -f "${ROOT}/.env.example" ]; then
  ENV_FILE_ARGS=(--env-file "${ROOT}/.env.example")
fi

# Dummy values satisfy module-level config reads during import; no DB/network is used.
SMOKE_ENV=(
  -e DATABASE_URL=postgresql+asyncpg://smoke:smoke@127.0.0.1:5432/smoke
  -e TEST_DATABASE_URL=postgresql+asyncpg://smoke:smoke@127.0.0.1:5432/smoke_test
  -e POSTGRES_POOL_SIZE=1
  -e POSTGRES_MAX_OVERFLOW=0
  -e DEFAULT_TOKEN_BUDGET=8192
  -e REPLANS_LIMIT=10
  -e LOCAL_EMBEDDING_MODEL=BAAI/bge-m3
  -e LOCAL_RERANKER_MODEL=BAAI/bge-reranker-v2-m3
  -e EMBEDDING_DEVICE=cpu
  -e RERANKER_DEVICE=cpu
)

echo "Running projection import smoke inside image (network isolated)..."
docker run --rm --network none "${ENV_FILE_ARGS[@]}" "${SMOKE_ENV[@]}" "${IMAGE}" python -c "
from app.services.agent_task_runtime_projection import _filter_interrupt_gaps, _scrub_review_warnings

gaps = ['Document index is not ready for this thread.']
filtered = _filter_interrupt_gaps(
    gaps,
    'Mara Quill (zephyr.pdf, page 1)',
    {'gaps': gaps},
)
assert filtered == gaps, filtered

warnings = [{
    'code': 'evidence_critic_issues',
    'details': {'issues': ['document index not ready', 'Unique finding']},
}]
scrubbed = _scrub_review_warnings(warnings, gaps)
issues = scrubbed[0]['details']['issues']
assert issues == ['document index not ready', 'Unique finding'], issues
print('rag_service_projection_import_smoke: ok')
"

echo "Running sentence pipeline smoke inside image (network isolated)..."
docker run --rm --network none "${ENV_FILE_ARGS[@]}" "${SMOKE_ENV[@]}" "${IMAGE}" python -c "
from app.services.document_pipeline import sentence_pipeline_identity

identity = sentence_pipeline_identity()
assert identity == 'en_core_web_sm:loaded', identity
print('rag_service_sentence_pipeline_smoke: ok')
"

echo "Running canvas v2 validate+compile smoke inside image (network isolated)..."
docker run --rm --network none "${ENV_FILE_ARGS[@]}" "${SMOKE_ENV[@]}" "${IMAGE}" python -c "
from app.services.canvas_v2_compile import compile_canvas_iframe_script
from app.services.canvas_v2_validator import validate_canvas_source

_PADDING = ' '.join(['word'] * 12)
_ALLOWED = {'src_doc_a'}
_samples = {
    'mdx': (
        f'# Findings\\n\\nEvidence supports the benchmark claim with enough detail. {_PADDING}\\n'
        '<Cite id=\"src_doc_a\" />\\n'
    ),
    'tsx': f'''import React from 'react';
import {{ Cite }} from '@askpdf/kit';

export default function Canvas() {{
  return (
    <article>
      <h1>Findings</h1>
      <p>Evidence summary with enough characters for validation. {_PADDING}</p>
      <Cite id=\"src_doc_a\" />
    </article>
  );
}}''',
}
for fmt, source in _samples.items():
    validation = validate_canvas_source(format=fmt, source=source, allowed_cite_ids=_ALLOWED)
    assert validation.ok, validation.errors
    compiled = compile_canvas_iframe_script(format=fmt, source=source)
    assert compiled.ok, compiled.error
    assert compiled.compiled_script and 'renderComponent' in compiled.compiled_script
print('rag_service_canvas_v2_runtime_smoke: ok')
"

