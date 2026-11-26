"""Numeric, algorithmic, and operational defaults for Enterprise RAG."""

from pathlib import Path

# Project paths
DEFAULT_CORPUS_RELATIVE_PATH: str = "data/corpus"
GOLDEN_DATASET_FILENAME: str = "golden_eval_dataset.json"
MARKDOWN_GLOB_PATTERN: str = "*.md"
FRONTMATTER_DELIMITER: str = "---"
DEFAULT_ENCODING: str = "utf-8"
ENV_FILE_NAME: str = ".env"
DEFAULT_LAB_MODE: bool = True
DEFAULT_CONTEXT_SHIELD_ENABLED: bool = True
DEFAULT_OUTPUT_ALLOWED_HOSTS: str = ""

# Chunking hyperparameters
DEFAULT_CHUNK_SIZE_TOKENS: int = 120
DEFAULT_CHUNK_OVERLAP_TOKENS: int = 24
DEFAULT_PARENT_CHUNK_TOKENS: int = 320
DEFAULT_CHILD_CHUNK_TOKENS: int = 80
DEFAULT_CHILD_OVERLAP_TOKENS: int = 16
SEMANTIC_BREAKPOINT_PERCENTILE: float = 75.0
MIN_CHUNK_CHAR_LENGTH: int = 20

# BM25 Okapi hyperparameters
BM25_K1_DEFAULT: float = 1.5
BM25_B_DEFAULT: float = 0.75

# Hybrid Retrieval, RRF, and MMR hyperparameters
RRF_K_CONSTANT: int = 60
DEFAULT_TOP_K_CANDIDATES: int = 15
DEFAULT_TOP_K_FINAL: int = 5
DEFAULT_DENSE_WEIGHT: float = 0.55
DEFAULT_SPARSE_WEIGHT: float = 0.45
MMR_LAMBDA_DEFAULT: float = 0.70

# Agentic Corrective RAG (CRAG) thresholds
CRAG_RELEVANCE_PASS_THRESHOLD: float = 0.25
CRAG_AMBIGUOUS_THRESHOLD: float = 0.18
CRAG_MAX_REWRITE_ATTEMPTS: int = 2

# GraphRAG traversal constants
GRAPH_PPR_ALPHA: float = 0.85
GRAPH_PPR_MAX_ITER: int = 50
GRAPH_PPR_TOLERANCE: float = 1e-6
GRAPH_MAX_HOPS: int = 2
GRAPH_TOP_ENTITIES_LIMIT: int = 8
GRAPH_RELATION_DEFAULT: str = "CO_OCCURS_WITH"
# (trigger phrase found in a sentence, relation label) — first match wins
GRAPH_RELATION_TRIGGERS: tuple[tuple[str, str], ...] = (
    ("depends on", "DEPENDS_ON"),
    ("owns", "OWNS"),
    ("owned by", "OWNED_BY"),
    ("escalates incidents to", "ESCALATES_TO"),
    ("escalations", "ESCALATES_TO"),
    ("emits settlement events to", "EMITS_TO"),
    ("consumes from", "CONSUMES_FROM"),
    ("page", "PAGES"),
)

# Semantic Cache constants
SEMANTIC_CACHE_SIMILARITY_THRESHOLD: float = 0.92
SEMANTIC_CACHE_TTL_SECONDS: int = 3600
SEMANTIC_CACHE_MAX_ENTRIES: int = 1024

# Cost estimation constants (USD per 1,000 tokens — reference blended enterprise tier)
ESTIMATED_INPUT_COST_PER_1K_USD: float = 0.00015
ESTIMATED_OUTPUT_COST_PER_1K_USD: float = 0.00060
ESTIMATED_EMBEDDING_COST_PER_1K_USD: float = 0.00002

# Deterministic Embedder projection seed & n-gram bounds
CHAR_NGRAM_MIN: int = 3
CHAR_NGRAM_MAX: int = 4

# Helper root resolver
PACKAGE_ROOT_PARENTS_INDEX: int = 3

def resolve_repo_root() -> Path:
    """Resolve the repository root deterministically from package location."""
    return Path(__file__).resolve().parents[PACKAGE_ROOT_PARENTS_INDEX]
