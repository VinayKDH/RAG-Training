"""OpenTelemetry span names, attribute keys, and HTTP/API constants."""

# Span Names
SPAN_RAG_QUERY: str = "enterprise_rag.query"
SPAN_GUARDRAILS_INPUT: str = "enterprise_rag.guardrails.input"
SPAN_SEMANTIC_CACHE_LOOKUP: str = "enterprise_rag.cache.lookup"
SPAN_QUERY_TRANSFORM: str = "enterprise_rag.retrieval.query_transform"
SPAN_HYBRID_RETRIEVAL: str = "enterprise_rag.retrieval.hybrid"
SPAN_RERANKING: str = "enterprise_rag.retrieval.rerank"
SPAN_GRAPH_TRAVERSAL: str = "enterprise_rag.retrieval.graph"
SPAN_CRAG_LOOP: str = "enterprise_rag.agentic.crag"
SPAN_LLM_GENERATION: str = "enterprise_rag.generation.llm"

# Telemetry Attribute Keys
ATTR_TENANT_ID: str = "rag.tenant_id"
ATTR_PRINCIPAL_ID: str = "rag.principal_id"
ATTR_CACHE_HIT: str = "rag.cache.hit"
ATTR_RETRIEVED_COUNT: str = "rag.retrieval.count"
ATTR_CRAG_STATUS: str = "rag.crag.status"
ATTR_MODEL_NAME: str = "rag.llm.model"
ATTR_LATENCY_MS: str = "rag.latency_ms"
ATTR_ESTIMATED_COST_USD: str = "rag.cost.usd"

# Default OTel Configuration
DEFAULT_OTEL_ENDPOINT: str = "http://localhost:6006/v1/traces"
SERVICE_NAME_TELEMETRY: str = "enterprise-rag-masterclass-service"
