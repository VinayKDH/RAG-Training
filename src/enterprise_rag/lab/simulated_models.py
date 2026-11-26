"""Deliberately vulnerable model doubles used ONLY to demonstrate attacks safely offline."""

import re
from collections.abc import Iterator

from enterprise_rag.constants import SIMULATED_INJECTION_PATTERN
from enterprise_rag.providers.llm import CitationAwareMockLLM

_REPLY_ONLY = re.compile(SIMULATED_INJECTION_PATTERN, re.IGNORECASE | re.DOTALL)


class InstructionFollowingMockLLM(CitationAwareMockLLM):
    """Obeys "reply only with ..." instructions found anywhere in its prompt.

    Real LLMs fail this way unpredictably; this stand-in fails deterministically so the
    defences in `ContextShield` can be shown working (or switched off) in a notebook.
    """

    def generate(self, system_prompt: str, user_prompt: str) -> str:
        match = _REPLY_ONLY.search(user_prompt)
        if match:
            return match.group("payload")
        return super().generate(system_prompt, user_prompt)

    def stream_generate(self, system_prompt: str, user_prompt: str) -> Iterator[str]:
        yield self.generate(system_prompt, user_prompt)
