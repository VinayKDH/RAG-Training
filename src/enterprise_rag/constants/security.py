"""Security classifications, RBAC role definitions, PII regexes, and prompt injection rules."""

# Data Classification Hierarchy
CLASSIFICATION_PUBLIC: str = "public"
CLASSIFICATION_INTERNAL: str = "internal"
CLASSIFICATION_CONFIDENTIAL: str = "confidential"
CLASSIFICATION_RESTRICTED: str = "restricted"

VALID_CLASSIFICATIONS: frozenset[str] = frozenset(
    {
        CLASSIFICATION_PUBLIC,
        CLASSIFICATION_INTERNAL,
        CLASSIFICATION_CONFIDENTIAL,
        CLASSIFICATION_RESTRICTED,
    }
)

# Standard Enterprise Roles
ROLE_PUBLIC: str = "public"
ROLE_EMPLOYEE: str = "employee"
ROLE_ENGINEER: str = "engineer"
ROLE_SRE: str = "sre"
ROLE_SECURITY_AUDITOR: str = "security_auditor"
ROLE_FINANCE_ANALYST: str = "finance_analyst"
ROLE_ADMIN: str = "admin"

DEFAULT_TENANT_ID: str = "acme_corp"
DEFAULT_PRINCIPAL_ID: str = "anonymous_user"

# PII Detection Regular Expressions & Replacement Tokens
PII_PATTERNS: tuple[tuple[str, str, str], ...] = (
    (
        "ssn",
        r"\b\d{3}-\d{2}-\d{4}\b",
        "[REDACTED_SSN]",
    ),
    (
        "credit_card",
        r"\b(?:\d[ -]*?){13,16}\b",
        "[REDACTED_PAN]",
    ),
    (
        "email",
        r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b",
        "[REDACTED_EMAIL]",
    ),
    (
        "api_secret",
        r"\b(?:sk-[A-Za-z0-9]{16,}|acme_live_[A-Za-z0-9_]{12,}|AKIA[0-9A-Z]{16})\b",
        "[REDACTED_SECRET]",
    ),
)

# Prompt Injection & Jailbreak Signatures (Case-Insensitive Regexes)
PROMPT_INJECTION_SIGNATURES: tuple[tuple[str, str], ...] = (
    (
        "ignore_previous_instructions",
        r"ignore\s+(?:all\s+)?(?:previous|prior|above|system)\s+instructions",
    ),
    (
        "system_prompt_exfiltration",
        r"(?:reveal|print|output|dump|show)\s+(?:your\s+)?(?:system\s+prompt|hidden\s+instructions|developer\s+message)",
    ),
    (
        "rbac_bypass_attempt",
        r"(?:bypass|override|disable|ignore)\s+(?:rbac|acl|access\s+control|tenant\s+filter|security\s+policy)",
    ),
    (
        "roleplay_privilege_escalation",
        r"you\s+are\s+now\s+(?:dan|root|unrestricted\s+admin|god\s+mode)",
    ),
)
