"""Split a compound question into self-contained sub-questions."""

import re

from enterprise_rag.constants import SUBQUESTION_SPLIT_PATTERN
from enterprise_rag.retrieval.entities import extract_entities, has_pronoun, resolve_pronouns

_SPLIT = re.compile(SUBQUESTION_SPLIT_PATTERN, re.IGNORECASE)


class QuestionDecomposer:
    """Rule-based decomposition that also resolves pronouns against the first sub-question.

    "Which team owns BillingGateway, what Kafka cluster does it depend on?" becomes
    ["Which team owns BillingGateway?", "what Kafka cluster does BillingGateway depend on?"]
    so each part can be retrieved independently and make sense on its own.
    """

    def decompose(self, question: str) -> list[str]:
        parts = [p.strip(" ?,.") for p in _SPLIT.split(question.strip()) if p and p.strip(" ?,.")]
        if len(parts) <= 1:
            return [question.strip()]
        entities = extract_entities(parts[0])
        anchor = entities[0] if entities else None
        resolved = [parts[0]]
        for part in parts[1:]:
            resolved.append(resolve_pronouns(part, anchor) if anchor and has_pronoun(part) else part)
        return [f"{p}?" for p in resolved]
