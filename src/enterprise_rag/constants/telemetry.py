"""Telemetry span names and attribute keys."""

# Span Names
SPAN_GUARDRAILS_INPUT: str = "enterprise_rag.guardrails.input"
SPAN_SEMANTIC_CACHE_LOOKUP: str = "enterprise_rag.cache.lookup"
SPAN_CRAG_LOOP: str = "enterprise_rag.agentic.crag"
SPAN_LLM_GENERATION: str = "enterprise_rag.generation.llm"

# Telemetry Attribute Keys
ATTR_CACHE_HIT: str = "rag.cache.hit"
ATTR_RETRIEVED_COUNT: str = "rag.retrieval.count"
ATTR_CRAG_STATUS: str = "rag.crag.status"
ATTR_MODEL_NAME: str = "rag.llm.model"
