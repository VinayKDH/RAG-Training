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
HEADER_REQUEST_ID: str = "X-Request-ID"

# Route Paths
ROUTE_HEALTH: str = "/health"
ROUTE_INGEST: str = "/v1/ingest"
ROUTE_QUERY: str = "/v1/query"
ROUTE_QUERY_STREAM: str = "/v1/query/stream"
ROUTE_EVALUATE: str = "/v1/evaluate"
ROUTE_METRICS: str = "/v1/metrics"

# Server-Sent Events (SSE) constants
SSE_MEDIA_TYPE: str = "text/event-stream"
SSE_EVENT_CITATIONS: str = "citations"
SSE_EVENT_TOKEN: str = "token"
SSE_EVENT_METADATA: str = "metadata"
SSE_EVENT_DONE: str = "done"

# Status Literals
STATUS_HEALTHY: str = "healthy"
STATUS_INGESTED: str = "ingested"
CRAG_STATUS_CORRECT: str = "correct"
CRAG_STATUS_AMBIGUOUS_REWRITTEN: str = "ambiguous_rewritten"
CRAG_STATUS_ABSTAINED: str = "insufficient_evidence"
