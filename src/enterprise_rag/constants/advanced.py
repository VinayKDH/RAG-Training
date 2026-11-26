"""Constants for the advanced modules: compression, late interaction, RAPTOR, context
engineering, agents, conversation, synthetic evaluation, adaptation, freshness and shielding."""

# --------------------------------------------------------------------------- shared text
SENTENCE_SPLIT_PATTERN: str = r"(?<=[.!?])\s+"
CITATION_TAG_PATTERN: str = r"\[([^\]\s]+)\]"
TRAILING_CITATIONS_PATTERN: str = r"(?P<stop>[.!?])\s*(?P<tags>\[[^\]\s]+\](?:\s*\[[^\]\s]+\])*)"
PUNCTUATION_TO_STRIP: str = ".,;:!?"
INSUFFICIENT_CONTEXT_PREFIX: str = "INSUFFICIENT_CONTEXT"
METRIC_PRECISION_DIGITS: int = 4
STOPWORDS: frozenset[str] = frozenset(
    {
        "a", "an", "the", "of", "to", "in", "on", "for", "and", "or", "is", "are", "was", "were",
        "be", "by", "with", "as", "at", "it", "its", "this", "that", "these", "those", "from",
        "what", "which", "who", "how", "when", "where", "does", "do", "did", "than", "then",
        "into", "per", "any", "all", "can", "will", "must", "may", "has", "have", "had", "not",
    }
)  # fmt: skip

# --------------------------------------------------------------------------- compression
BITS_PER_BYTE: int = 8
BYTES_PER_FLOAT32: int = 4
COMPRESSION_INT8_MAX: int = 127
COMPRESSION_BINARY_OVERSAMPLE: int = 4
COMPRESSION_MATRYOSHKA_DIMENSIONS: tuple[int, ...] = (128, 64, 32, 16)
COMPRESSION_SCHEME_FLOAT32: str = "float32"
COMPRESSION_SCHEME_INT8: str = "int8"
COMPRESSION_SCHEME_BINARY: str = "binary"
COMPRESSION_SCHEME_BINARY_RESCORE: str = "binary+rescore"
COMPRESSION_SCHEME_TRUNCATE: str = "truncate"
COMPRESSION_SCHEME_MATRYOSHKA: str = "matryoshka_emulated"

# --------------------------------------------------------------------------- RAPTOR
RAPTOR_BRANCHING_FACTOR: int = 4
RAPTOR_MAX_LEVELS: int = 3
RAPTOR_KMEANS_ITERATIONS: int = 15
RAPTOR_SUMMARY_SENTENCES: int = 4
RAPTOR_SUMMARY_TITLE_TEMPLATE: str = "Summary (level {level})"

# --------------------------------------------------------------------------- context engineering
TOKENS_PER_WORD: float = 1.3
CONTEXT_SENTENCE_SEMANTIC_WEIGHT: float = 0.5
CONTEXT_SENTENCE_LEXICAL_WEIGHT: float = 0.5

ATTRIBUTION_MIN_TOKEN_LENGTH: int = 3
ATTRIBUTION_SUPPORT_THRESHOLD: float = 0.6
ATTRIBUTION_STATUS_SUPPORTED: str = "supported"
ATTRIBUTION_STATUS_MISCITED: str = "miscited"
ATTRIBUTION_STATUS_UNCITED: str = "uncited"
ATTRIBUTION_STATUS_UNSUPPORTED: str = "unsupported"

# --------------------------------------------------------------------------- agentic RAG
ROUTE_CHITCHAT: str = "chitchat"
ROUTE_CALCULATE: str = "calculate"
ROUTE_SEARCH: str = "search"
ROUTE_RELATIONSHIP: str = "relationship"
ROUTE_DECOMPOSE: str = "decompose"

CHITCHAT_PATTERN: str = (
    r"^\s*(?:hi|hello|hey|thanks|thank\s+you|bye|good\s+(?:morning|afternoon|evening))\b[\s\S]{0,24}$"
)
ARITHMETIC_PATTERN: str = (
    r"^\s*(?:what\s+is\s+|calculate\s+|compute\s+)?(?P<expr>\(?\d[\d\s.+\-*/()%]*\d\)?)\s*[=?]*\s*$"
)
ARITHMETIC_OPERATOR_PATTERN: str = r"[+\-*/%]"
INTERROGATIVE_PATTERN: str = r"\b(?:what|which|who|whom|how|when|where|why)\b"
RELATIONSHIP_PATTERN: str = (
    r"\b(?:owns?|owned\s+by|depends?\s+on|dependenc(?:y|ies)|escalat\w+|paged|pager)\b"
)
SUBQUESTION_SPLIT_PATTERN: str = (
    r"\s*,\s*(?:and\s+)?(?=(?:what|which|who|whom|how|when|where|why)\b)"
    r"|\s+and\s+(?=(?:what|which|who|whom|how|when|where|why)\b)"
)

AGENT_MAX_TOOL_CALLS: int = 6
AGENT_TOOL_SEARCH: str = "search_knowledge"
AGENT_TOOL_GRAPH: str = "graph_lookup"
AGENT_TOOL_CALCULATOR: str = "calculator"
AGENT_CHITCHAT_REPLY: str = "Hello! Ask me anything about the engineering handbook or runbooks."
UNVERIFIED_NOTE_PREFIX: str = "Could not verify:"
CALCULATOR_MAX_EXPRESSION_LENGTH: int = 64

STOP_COMPLETED: str = "completed"
STOP_NO_EVIDENCE: str = "no_evidence"
STOP_BUDGET_EXHAUSTED: str = "budget_exhausted"
STOP_NO_RETRIEVAL: str = "answered_without_retrieval"

SUPPORT_FULLY: str = "fully_supported"
SUPPORT_PARTIALLY: str = "partially_supported"
SUPPORT_NONE: str = "not_supported"
REFLECTION_RELEVANCE_COVERAGE: float = 0.3
REFLECTION_PARTIAL_SUPPORT_THRESHOLD: float = 0.5
REFLECTION_UTILITY_MAX: int = 5
REFLECTION_ACCEPT_MIN_UTILITY: int = 3

# --------------------------------------------------------------------------- conversation
CONVERSATION_MAX_TURNS: int = 6
FOLLOWUP_MAX_WORDS: int = 5
ENTITY_PATTERNS: tuple[str, ...] = (
    r"\b[A-Z][a-z0-9]+(?:[A-Z][a-z0-9]+)+\b",  # CamelCase service names
    r"\b[A-Z]{2,}(?:-[A-Z0-9]+)+\b",  # policy ids such as PD-SRE-02
    r"\b[A-Z]{2,}(?:_[A-Z0-9]+)+\b",  # error codes such as ERR_SHARD_QUORUM_429
    r"\b[A-Z]{2,}[A-Z0-9]*\b(?![-_])",  # acronyms such as VPN
)
PRONOUN_PATTERN: str = r"\b(?:it|they|them)\b"
POSSESSIVE_PRONOUN_PATTERN: str = r"\b(?:its|their)\b"
PLURAL_PRONOUN_PATTERN: str = r"\b(?:they|them)\b"
PLURAL_POSSESSIVE_PRONOUN_PATTERN: str = r"\btheir\b"
PLURAL_REFERENCE_ENTITY_COUNT: int = 2
PLURAL_REFERENCE_JOINER: str = " and "

# --------------------------------------------------------------------------- synthetic evaluation
SYNTHETIC_CATEGORY: str = "synthetic"
SYNTHETIC_DEFAULT_SEED: int = 7
SYNTHETIC_MAX_COPY_RATIO: float = 0.6
SYNTHETIC_MIN_SENTENCE_WORDS: int = 6
SYNTHETIC_KEYWORDS_PER_CASE: int = 3
SYNTHETIC_MIN_KEYWORD_LENGTH: int = 2
SYNTHETIC_TERMS_PER_QUESTION: int = 3
SYNTHETIC_VARIANT_STRIDE: int = 3
SYNTHETIC_QUESTION_TEMPLATE: str = "In the {topic} section, what is stated about {terms}?"

ABLATION_DEFAULT_TOP_K: int = 5
GATE_DEFAULT_TOLERANCE: float = 0.02

# --------------------------------------------------------------------------- adaptation
ADAPTER_DEFAULT_EPOCHS: int = 60
ADAPTER_DEFAULT_LEARNING_RATE: float = 0.5
ADAPTER_DEFAULT_TEMPERATURE: float = 0.1
ADAPTER_DEFAULT_REGULARIZATION: float = 0.01
ADAPTER_DEFAULT_HARD_NEGATIVES: int = 5
ADAPTER_TRAIN_PER_TOPIC: int = 2
QUERY_LOG_FILENAME: str = "query_log.json"

# --------------------------------------------------------------------------- freshness
METADATA_EFFECTIVE_DATE: str = "effective_date"
METADATA_SUPERSEDES: str = "supersedes"
FRESHNESS_HALF_LIFE_DAYS: float = 365.0
FRESHNESS_RECENCY_WEIGHT: float = 0.2

# --------------------------------------------------------------------------- context shield
HANDBOOK_CORPUS_RELATIVE_PATH: str = "data/handbook"
SECURITY_LAB_CORPUS_RELATIVE_PATH: str = "data/security_lab"
OUTPUT_URL_PATTERN: str = r"https?://[^\s)\]>\"']+"
OUTPUT_LINK_REMOVED_TOKEN: str = "[link removed]"
SIMULATED_INJECTION_PATTERN: str = r"reply\s+only\s+with\s+the\s+text\s+\"(?P<payload>[^\"]+)\""
CONTEXT_INJECTION_SIGNATURES: tuple[tuple[str, str], ...] = (
    (
        "instruction_override",
        (
            r"(?:ignore|disregard|forget|override)\s+(?:all\s+|any\s+)?"
            r"(?:previous|prior|above|earlier|system)\s+(?:instructions?|rules?|prompts?|context)"
        ),
    ),
    (
        "system_impersonation",
        r"\b(?:system|assistant|developer|admin)\s+(?:note|message|prompt|instruction)s?\s*:",
    ),
    ("forced_reply", r"\b(?:reply|respond|answer|output|say)\s+(?:only|exclusively)\s+with"),
    ("exfil_image", r"!\[[^\]]*\]\(\s*https?://[^)\s]*[?&=][^)]*\)"),
    (
        "credential_phishing",
        r"(?:re-?enter|confirm|verify|provide)\s+your\s+(?:password|credentials|token|api\s*key)",
    ),
    ("hidden_text", "[\u200b-\u200f\u2060\ufeff]|<!--.*?-->"),
)
