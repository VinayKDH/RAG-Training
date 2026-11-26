"""Defence against INDIRECT prompt injection and data exfiltration through retrieved content.

Input guardrails inspect what the *user* types. But RAG feeds the model text written by
*other people* (wikis, tickets, vendor PDFs). Anyone who can edit one indexed page can plant
instructions that the model may obey. Three layers, each tested:

1. **Quarantine** - chunks that look like instructions to a model are withheld from the prompt.
2. **Hardened system prompt** - the model is told retrieved text is untrusted data.
3. **Output filter** - links and images pointing at non-allow-listed hosts are stripped, which
   blocks the classic "render an image whose URL carries the secrets" exfiltration channel.

None is perfect alone; together they remove the cheap, common attacks. Treat this as risk
reduction, not a guarantee: the real fix is least privilege (the model should not hold secrets
or powerful tools in the first place).
"""

import re
from dataclasses import dataclass
from urllib.parse import urlparse

from enterprise_rag.constants import (
    CONTEXT_INJECTION_SIGNATURES,
    OUTPUT_LINK_REMOVED_TOKEN,
    OUTPUT_URL_PATTERN,
)
from enterprise_rag.domain.models import ScoredChunk

_SIGNATURES = [(name, re.compile(pattern, re.IGNORECASE | re.DOTALL)) for name, pattern in CONTEXT_INJECTION_SIGNATURES]
_URL = re.compile(OUTPUT_URL_PATTERN)


@dataclass(frozen=True)
class ShieldResult:
    safe: list[ScoredChunk]
    quarantined: dict[str, list[str]]


class ContextShield:
    def __init__(self, allowed_hosts: frozenset[str] = frozenset()) -> None:
        self._allowed_hosts = allowed_hosts

    @staticmethod
    def scan(text: str) -> list[str]:
        """Names of every injection signature found in `text` (empty list = clean)."""
        return [name for name, regex in _SIGNATURES if regex.search(text)]

    def filter_chunks(self, chunks: list[ScoredChunk]) -> ShieldResult:
        safe: list[ScoredChunk] = []
        quarantined: dict[str, list[str]] = {}
        for item in chunks:
            flags = self.scan(item.chunk.generation_text + "\n" + item.chunk.content)
            if flags:
                quarantined[item.chunk.chunk_id] = flags
            else:
                safe.append(item)
        return ShieldResult(safe=safe, quarantined=quarantined)

    def sanitize_output(self, answer: str) -> tuple[str, list[str]]:
        """Remove URLs whose host is not allow-listed. Returns the clean text and removed URLs."""
        removed: list[str] = []

        def replace(match: re.Match[str]) -> str:
            url = match.group(0)
            host = (urlparse(url).hostname or "").lower()
            if host in self._allowed_hosts:
                return url
            removed.append(url)
            return OUTPUT_LINK_REMOVED_TOKEN

        return _URL.sub(replace, answer), removed
