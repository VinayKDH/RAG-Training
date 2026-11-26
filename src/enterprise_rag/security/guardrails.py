"""Enterprise Guardrails: PII Redaction & Prompt Injection Detection."""

import re
from dataclasses import dataclass

from enterprise_rag.constants import PII_PATTERNS, PROMPT_INJECTION_SIGNATURES


@dataclass(frozen=True)
class GuardrailInspectionResult:
    """Outcome of inspecting user input or document content."""

    sanitized_text: str
    blocked: bool
    triggered_rules: list[str]


class EnterpriseGuardrails:
    """Defense-in-depth input/ingestion sanitizer for PII and prompt injection."""

    def __init__(self) -> None:
        self._pii_compiled = [
            (name, re.compile(pattern), replacement)
            for name, pattern, replacement in PII_PATTERNS
        ]
        self._injection_compiled = [
            (name, re.compile(pattern, re.IGNORECASE))
            for name, pattern in PROMPT_INJECTION_SIGNATURES
        ]

    def redact_pii(self, text: str) -> tuple[str, list[str]]:
        sanitized = text
        redacted_types: list[str] = []
        for pii_name, regex, replacement in self._pii_compiled:
            if regex.search(sanitized):
                sanitized = regex.sub(replacement, sanitized)
                redacted_types.append(f"pii:{pii_name}")
        return sanitized, redacted_types

    def detect_prompt_injection(self, text: str) -> list[str]:
        hits: list[str] = []
        for rule_name, regex in self._injection_compiled:
            if regex.search(text):
                hits.append(f"injection:{rule_name}")
        return hits

    def inspect_query(self, query: str) -> GuardrailInspectionResult:
        injection_hits = self.detect_prompt_injection(query)
        sanitized, pii_hits = self.redact_pii(query)
        all_flags = injection_hits + pii_hits
        return GuardrailInspectionResult(
            sanitized_text=sanitized,
            blocked=len(injection_hits) > 0,
            triggered_rules=all_flags,
        )
