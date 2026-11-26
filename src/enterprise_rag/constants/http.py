"""HTTP routes, headers, SSE event names, and API metadata constants."""

API_TITLE: str = "Enterprise RAG Reference Architecture API"
API_DESCRIPTION: str = (
    "Multi-tenant, RBAC-enforced Hybrid + Graph + Corrective RAG service "
    "with Semantic Caching, Guardrails, Evaluation, and SSE Citations."
)
API_VERSION: str = "1.0.0"

# Custom Enterprise Identity Headers
HEADER_TENANT_ID: str = "X-Tenant-ID"
HEADER_USER_ID: str = "X-User-ID"
HEADER_USER_ROLES: str = "X-User-Roles"

# Route Paths
ROUTE_HEALTH: str = "/health"
ROUTE_INGEST: str = "/v1/ingest"
ROUTE_QUERY: str = "/v1/query"
ROUTE_QUERY_STREAM: str = "/v1/query/stream"
ROUTE_EVALUATE: str = "/v1/evaluate"
ROUTE_METRICS: str = "/v1/metrics"

# Learner-lab routes (only mounted when RAG_LAB_MODE is enabled)
ROUTE_LAB_PREFIX: str = "/v1/lab"
ROUTE_LAB_CONFIG: str = "/config"
ROUTE_LAB_DOCUMENTS: str = "/documents"
ROUTE_LAB_DOCUMENT_DETAIL: str = "/documents/{doc_id}"
ROUTE_LAB_COMPARE: str = "/compare"
ROUTE_LAB_CHUNK_PREVIEW: str = "/chunk-preview"
ROUTE_LAB_GRAPH: str = "/graph"
ROUTE_LAB_ACCESS_MATRIX: str = "/access-matrix"
ROUTE_LAB_RESET: str = "/reset"

# Advanced learner-lab routes (labs 07-12), mounted under ROUTE_LAB_PREFIX
ROUTE_ADV_PREFIX: str = f"{ROUTE_LAB_PREFIX}/advanced"
ROUTE_ADV_CATALOG: str = "/catalog"
ROUTE_ADV_COMPRESSION: str = "/compression"
ROUTE_ADV_LATE: str = "/late-interaction"
ROUTE_ADV_CONTEXT: str = "/context"
ROUTE_ADV_RAPTOR: str = "/raptor"
ROUTE_ADV_RAPTOR_SEARCH: str = "/raptor/search"
ROUTE_ADV_AGENT: str = "/agent"
ROUTE_ADV_CHAT: str = "/chat"
ROUTE_ADV_ABLATION: str = "/evaluation/ablation"
ROUTE_ADV_GATE: str = "/evaluation/gate"
ROUTE_ADV_FRESHNESS: str = "/freshness"
ROUTE_ADV_SECURITY: str = "/security/overview"
ROUTE_ADV_ATTACK: str = "/security/attack"
ROUTE_ADV_SCAN: str = "/security/scan"
ROUTE_ADV_SANITIZE: str = "/security/sanitize"
ROUTE_ADV_SCORECARD: str = "/capstone/scorecard"
ROUTE_ADV_DRILLS: str = "/capstone/drills"
TAG_LAB_ADVANCED: str = "lab-advanced"

# Static learner UI
UI_MOUNT_PATH: str = "/ui"
UI_STATIC_DIR_NAME: str = "web"
HTTP_STATUS_UNPROCESSABLE: int = 422
ERROR_LAB_DISABLED: str = "Lab mode is disabled."
ERROR_DOCUMENT_NOT_FOUND: str = "Document not found."
ERROR_UNKNOWN_CHUNKER: str = "Unknown chunker."
ERROR_PREVIEW_SOURCE: str = "Provide exactly one of 'text' or 'doc_id'."
ERROR_TENANT_MISMATCH: str = "Documents may only be written to the caller's own tenant."
TAG_CORE: str = "core"
TAG_LAB: str = "lab"

# Server-Sent Events (SSE) constants
SSE_MEDIA_TYPE: str = "text/event-stream"
SSE_EVENT_CITATIONS: str = "citations"
SSE_EVENT_TOKEN: str = "token"
SSE_EVENT_DONE: str = "done"

# Status Literals
STATUS_HEALTHY: str = "healthy"
STATUS_INGESTED: str = "ingested"
CRAG_STATUS_CORRECT: str = "correct"
CRAG_STATUS_AMBIGUOUS_REWRITTEN: str = "ambiguous_rewritten"
CRAG_STATUS_ABSTAINED: str = "insufficient_evidence"
CRAG_STATUS_BLOCKED: str = "blocked_by_guardrail"
