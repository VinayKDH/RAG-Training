"""Synthetic test-set generation: build evaluation questions from your own corpus.

Hand-written golden sets are small and go stale. Generating (question, source chunk) pairs
from the corpus gives hundreds of cases for free, with ground truth by construction. Two
traps must be controlled, and both are controlled here:

* **Lexical leakage.** If the question copies the answer sentence, BM25 "finds" it trivially
  and every retriever looks great. Candidates that copy too much are rejected.
* **Access realism.** Each case runs as a role that can legitimately read the source chunk.
"""

import random
import re
from dataclasses import dataclass
from typing import Protocol

from enterprise_rag.constants import (
    PUNCTUATION_TO_STRIP,
    ROLE_ADMIN,
    SENTENCE_SPLIT_PATTERN,
    STOPWORDS,
    SYNTHETIC_CATEGORY,
    SYNTHETIC_DEFAULT_SEED,
    SYNTHETIC_KEYWORDS_PER_CASE,
    SYNTHETIC_MAX_COPY_RATIO,
    SYNTHETIC_MIN_KEYWORD_LENGTH,
    SYNTHETIC_MIN_SENTENCE_WORDS,
    SYNTHETIC_QUESTION_PROMPT_TEMPLATE,
    SYNTHETIC_QUESTION_TEMPLATE,
    SYNTHETIC_TERMS_PER_QUESTION,
    SYNTHETIC_VARIANT_STRIDE,
)
from enterprise_rag.domain.models import Chunk
from enterprise_rag.domain.protocols import LLMProvider
from enterprise_rag.retrieval.tokens import content_tokens, normalized_tokens

_SENTENCE_SPLIT = re.compile(SENTENCE_SPLIT_PATTERN)
_ANSWER_TOKEN = re.compile(r"[A-Za-z_]*\d[\w\-.:]*|[A-Z]{2,}[A-Z0-9_\-]+")


@dataclass(frozen=True)
class SyntheticCase:
    case_id: str
    question: str
    tenant_id: str
    roles: tuple[str, ...]
    expected_doc_ids: tuple[str, ...]
    expected_keywords: tuple[str, ...]
    source_chunk_id: str
    variant: int = 0
    category: str = SYNTHETIC_CATEGORY

    def to_golden(self) -> dict[str, object]:
        """Same schema as `golden_eval_dataset.json`, so every evaluator accepts it."""
        return {
            "case_id": self.case_id,
            "question": self.question,
            "tenant_id": self.tenant_id,
            "roles": list(self.roles),
            "expected_doc_ids": list(self.expected_doc_ids),
            "expected_keywords": list(self.expected_keywords),
            "category": self.category,
        }


class QuestionWriter(Protocol):
    def write(self, chunk: Chunk, sentence: str, variant: int) -> str | None: ...


def content_terms(sentence: str) -> list[str]:
    """Distinctive non-numeric words of a sentence, longest first (a cheap salience proxy)."""
    seen: dict[str, None] = {}
    for token in normalized_tokens(sentence):
        if token in STOPWORDS or _ANSWER_TOKEN.fullmatch(token) or len(token) < 4:
            continue
        seen.setdefault(token)
    return sorted(seen, key=lambda t: (-len(t), t))


class TemplateQuestionWriter:
    """Offline writer: asks about a section using a *disjoint* word subset per variant.

    It cannot paraphrase like an LLM, but different variants share few words, which is
    exactly the vocabulary mismatch real users create.
    """

    def write(self, chunk: Chunk, sentence: str, variant: int) -> str | None:
        terms = content_terms(sentence)
        picked = terms[variant :: SYNTHETIC_VARIANT_STRIDE][:SYNTHETIC_TERMS_PER_QUESTION]
        if len(picked) < SYNTHETIC_TERMS_PER_QUESTION:
            return None
        topic = chunk.section_path.split(">")[-1].strip() or chunk.title
        return SYNTHETIC_QUESTION_TEMPLATE.format(topic=topic.lower(), terms=" ".join(picked))


class LLMQuestionWriter:
    """Natural questions from any `LLMProvider` (recommended with a real model)."""

    def __init__(self, llm: LLMProvider) -> None:
        self._llm = llm

    def write(self, chunk: Chunk, sentence: str, variant: int) -> str | None:
        text = self._llm.generate(
            "You write realistic questions an employee would ask.",
            SYNTHETIC_QUESTION_PROMPT_TEMPLATE.format(passage=sentence),
        ).strip()
        return text.splitlines()[0].strip() if text else None


def answer_keywords(sentence: str) -> tuple[str, ...]:
    """Numbers and identifiers in the sentence: the checkable facts of the answer."""
    cleaned = (t.strip(PUNCTUATION_TO_STRIP) for t in _ANSWER_TOKEN.findall(sentence))
    distinct = dict.fromkeys(t for t in cleaned if len(t) >= SYNTHETIC_MIN_KEYWORD_LENGTH)
    return tuple(distinct)[:SYNTHETIC_KEYWORDS_PER_CASE]


def copy_ratio(question: str, sentence: str) -> float:
    """Share of the answer sentence's distinct words that the question repeats."""
    sentence_terms = content_tokens(sentence, 1)
    if not sentence_terms:
        return 1.0
    return len(content_tokens(question, 1) & sentence_terms) / len(sentence_terms)


class SyntheticTestsetGenerator:
    def __init__(
        self,
        writer: QuestionWriter | None = None,
        seed: int = SYNTHETIC_DEFAULT_SEED,
        max_copy_ratio: float = SYNTHETIC_MAX_COPY_RATIO,
    ) -> None:
        self._writer = writer or TemplateQuestionWriter()
        self._seed = seed
        self._max_copy_ratio = max_copy_ratio

    @staticmethod
    def _fact_sentence(chunk: Chunk) -> str | None:
        for raw in _SENTENCE_SPLIT.split(chunk.content.replace("\n", " ")):
            sentence = raw.strip()
            if (
                len(sentence.split()) >= SYNTHETIC_MIN_SENTENCE_WORDS
                and _ANSWER_TOKEN.search(sentence)
            ):
                return sentence
        return None

    @staticmethod
    def _reader_role(chunk: Chunk) -> str:
        ordinary = sorted(chunk.acl.allowed_roles - {ROLE_ADMIN})
        return ordinary[0] if ordinary else ROLE_ADMIN

    def generate(self, chunks: list[Chunk], variants: int = 1) -> list[SyntheticCase]:
        """One case per (chunk, variant) that passes the leakage filter, in stable order."""
        ordered = sorted(chunks, key=lambda c: c.chunk_id)
        random.Random(self._seed).shuffle(ordered)
        cases: list[SyntheticCase] = []
        seen_questions: set[str] = set()
        for chunk in ordered:
            sentence = self._fact_sentence(chunk)
            if sentence is None:
                continue
            keywords = answer_keywords(sentence)
            for variant in range(variants):
                question = self._writer.write(chunk, sentence, variant)
                if (
                    not question
                    or question.lower() in seen_questions
                    or copy_ratio(question, sentence) > self._max_copy_ratio
                ):
                    continue
                seen_questions.add(question.lower())
                cases.append(
                    SyntheticCase(
                        case_id=f"syn_{len(cases) + 1:03d}",
                        question=question,
                        tenant_id=chunk.acl.tenant_id,
                        roles=(self._reader_role(chunk),),
                        expected_doc_ids=(chunk.doc_id,),
                        expected_keywords=keywords,
                        source_chunk_id=chunk.chunk_id,
                        variant=variant,
                    )
                )
        return cases
