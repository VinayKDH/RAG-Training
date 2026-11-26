"""Turn a context-dependent follow-up into a standalone, retrievable question."""

from collections.abc import Iterable

from enterprise_rag.constants import FOLLOWUP_MAX_WORDS, PLURAL_REFERENCE_ENTITY_COUNT
from enterprise_rag.conversation.session import Turn
from enterprise_rag.retrieval.entities import (
    extract_entities,
    has_plural_pronoun,
    has_pronoun,
    resolve_plural_pronouns,
    resolve_pronouns,
)


class HistoryAwareRewriter:
    """Resolves "it", "that", "their" and bare fragments against the conversation topic.

    Retrieval never sees chat history, so "What does it depend on?" would search for the
    word "it". Rewriting first is the standard fix ("condense question" step). This rule
    based version is deterministic; production systems often use an LLM for the same job.
    """

    @staticmethod
    def _latest_topic(turns: Iterable[Turn]) -> str | None:
        for turn in reversed(list(turns)):
            for text in (turn.standalone_question, turn.answer):
                entities = extract_entities(text)
                if entities:
                    return entities[0]
        return None

    @staticmethod
    def _recent_entities(turns: Iterable[Turn], count: int) -> list[str]:
        """The `count` most recent distinct entities, oldest first.

        What the *user* asked about outranks what the *answer* happened to mention, so
        questions are scanned first and answers only top up the list.
        """
        history = list(reversed(list(turns)))
        found: list[str] = []
        for texts in ([t.standalone_question for t in history], [t.answer for t in history]):
            for text in texts:
                for entity in extract_entities(text):
                    if entity not in found and len(found) < count:
                        found.append(entity)
        return found[::-1]

    def rewrite(self, question: str, turns: Iterable[Turn]) -> str:
        history = list(turns)
        topic = self._latest_topic(history)
        already_standalone = bool(extract_entities(question)) and not has_pronoun(question)
        if topic is None or already_standalone:
            return question
        if has_plural_pronoun(question):
            entities = self._recent_entities(history, PLURAL_REFERENCE_ENTITY_COUNT)
            return resolve_plural_pronouns(question, entities)
        if has_pronoun(question):
            return resolve_pronouns(question, topic)
        if len(question.split()) <= FOLLOWUP_MAX_WORDS:
            return f"{question.rstrip('?')} regarding {topic}?"
        return question
