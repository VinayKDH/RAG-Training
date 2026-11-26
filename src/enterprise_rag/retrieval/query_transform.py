"""Query Transformation Strategies: Multi-Query Expansion, HyDE, and Step-Back Prompting."""

import re

from enterprise_rag.constants import (
    HYDE_PROMPT_TEMPLATE,
    MULTI_QUERY_PROMPT_TEMPLATE,
    STEP_BACK_PROMPT_TEMPLATE,
)
from enterprise_rag.domain.protocols import LLMProvider

_LIST_PREFIX_REGEX = re.compile(r"^[\-\•\d\.\s]+")


class QueryTransformer:
    """Generates enriched retrieval queries to bridge vocabulary & abstraction gaps."""

    def __init__(self, llm: LLMProvider) -> None:
        self._llm = llm

    def expand_multi_query(self, question: str) -> list[str]:
        raw = self._llm.generate(
            system_prompt="You are a search query expansion specialist.",
            user_prompt=MULTI_QUERY_PROMPT_TEMPLATE.format(question=question),
        )
        variants = [
            _LIST_PREFIX_REGEX.sub("", line).strip()
            for line in raw.splitlines()
            if line.strip()
        ]
        deduped: list[str] = [question]
        for v in variants:
            if v and v.lower() not in {q.lower() for q in deduped}:
                deduped.append(v)
        return deduped[:4]

    def generate_hyde_passage(self, question: str) -> str:
        """Hypothetical Document Embeddings (HyDE): embed a plausible answer passage."""
        return self._llm.generate(
            system_prompt="You write concise technical reference passages.",
            user_prompt=HYDE_PROMPT_TEMPLATE.format(question=question),
        ).strip()

    def generate_step_back_query(self, question: str) -> str:
        """Step-Back Prompting: abstract specific details into architectural principles."""
        return self._llm.generate(
            system_prompt="You abstract narrow questions into broader architectural queries.",
            user_prompt=STEP_BACK_PROMPT_TEMPLATE.format(question=question),
        ).strip()
