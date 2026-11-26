"""Provider identifiers, model names, vector store collections, and dimensions."""

# Provider Backend Identifiers
PROVIDER_MOCK: str = "mock"
PROVIDER_OPENAI: str = "openai"
PROVIDER_ANTHROPIC: str = "anthropic"
PROVIDER_OLLAMA: str = "ollama"

VECTOR_BACKEND_MEMORY: str = "memory"
VECTOR_BACKEND_QDRANT: str = "qdrant"

CACHE_BACKEND_MEMORY: str = "memory"
CACHE_BACKEND_REDIS: str = "redis"

# Default Model Names
DEFAULT_OPENAI_CHAT_MODEL: str = "gpt-4o-mini"
DEFAULT_OPENAI_EMBEDDING_MODEL: str = "text-embedding-3-small"
DEFAULT_ANTHROPIC_CHAT_MODEL: str = "claude-3-5-sonnet-latest"
DEFAULT_OLLAMA_BASE_URL: str = "http://localhost:11434"
DEFAULT_OLLAMA_CHAT_MODEL: str = "llama3.2"
DEFAULT_OLLAMA_EMBEDDING_MODEL: str = "nomic-embed-text"
MOCK_MODEL_IDENTIFIER: str = "deterministic-enterprise-mock-v1"

# Embedding Vector Dimensions
MOCK_EMBEDDING_DIMENSION: int = 256
OPENAI_SMALL_EMBEDDING_DIMENSION: int = 1536
OLLAMA_NOMIC_EMBEDDING_DIMENSION: int = 768

# Infrastructure Endpoints & Collection Names
DEFAULT_QDRANT_URL: str = "http://localhost:6333"
DEFAULT_QDRANT_COLLECTION: str = "enterprise_knowledge_v1"
DEFAULT_REDIS_URL: str = "redis://localhost:6379/0"
REDIS_CACHE_KEY_PREFIX: str = "erag:semcache:"

# Domain Synonym Clusters for Deterministic Offline Semantic Space
DOMAIN_SYNONYM_CLUSTERS: tuple[tuple[str, ...], ...] = (
    ("failover", "drain", "quorum", "raft", "leader", "mitigation", "err_shard_quorum_429"),
    ("rate", "limit", "quota", "rps", "burst", "throttle", "429", "concurrent"),
    ("billing", "billinggateway", "ledger", "payment", "corepayments", "invoice", "kafka"),
    ("encryption", "dek", "cmek", "kms", "rotate", "rotation", "key", "soc2", "worm", "audit"),
    ("margin", "arr", "revenue", "cogs", "finance", "spend", "quarter", "q3", "saving", "cache"),
    ("pagerduty", "escalate", "escalation", "oncall", "incident", "sev1", "pd-fin-01", "pd-sre-99"),
    ("rbac", "acl", "security", "tenant", "filter", "authorization", "role", "confidential"),
)
