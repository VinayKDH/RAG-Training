"""Query routing: choose the cheapest strategy that can answer the question."""

import re
from dataclasses import dataclass

from enterprise_rag.constants import (
    ARITHMETIC_OPERATOR_PATTERN,
    ARITHMETIC_PATTERN,
    CHITCHAT_PATTERN,
    INTERROGATIVE_PATTERN,
    RELATIONSHIP_PATTERN,
    ROUTE_CALCULATE,
    ROUTE_CHITCHAT,
    ROUTE_DECOMPOSE,
    ROUTE_RELATIONSHIP,
    ROUTE_SEARCH,
)

_CHITCHAT = re.compile(CHITCHAT_PATTERN, re.IGNORECASE)
_ARITHMETIC = re.compile(ARITHMETIC_PATTERN, re.IGNORECASE)
_OPERATOR = re.compile(ARITHMETIC_OPERATOR_PATTERN)
_INTERROGATIVE = re.compile(INTERROGATIVE_PATTERN, re.IGNORECASE)
_RELATIONSHIP = re.compile(RELATIONSHIP_PATTERN, re.IGNORECASE)


@dataclass(frozen=True)
class RoutePlan:
    route: str
    reason: str


class QueryRouter:
    """Rule-based router. In production this is often a small classifier or an LLM call;
    the contract (question in, strategy out) is identical, so the two are interchangeable.
    """

    def route(self, question: str) -> RoutePlan:
        text = question.strip()
        if _CHITCHAT.match(text):
            return RoutePlan(ROUTE_CHITCHAT, "greeting or thanks: no knowledge needed")
        arithmetic = _ARITHMETIC.match(text)
        if arithmetic and _OPERATOR.search(arithmetic.group("expr")):
            return RoutePlan(ROUTE_CALCULATE, "pure arithmetic: use the calculator, not retrieval")
        interrogatives = len(_INTERROGATIVE.findall(text))
        if interrogatives >= 2:
            return RoutePlan(
                ROUTE_DECOMPOSE, f"{interrogatives} separate questions in one: answer each in turn"
            )
        if _RELATIONSHIP.search(text):
            return RoutePlan(ROUTE_RELATIONSHIP, "asks about ownership or dependencies: use the graph")
        return RoutePlan(ROUTE_SEARCH, "single factual lookup: one hybrid search")
