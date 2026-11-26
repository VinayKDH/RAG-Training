"""Tools an agent may call. Every tool runs with the *caller's* identity, never the agent's."""

import ast
import operator
import re
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Protocol

from enterprise_rag.constants import ARITHMETIC_PATTERN, CALCULATOR_MAX_EXPRESSION_LENGTH
from enterprise_rag.domain.models import Citation, ScoredChunk, UserPrincipal
from enterprise_rag.engine import EnterpriseRAGOrchestrator

_ARITHMETIC = re.compile(ARITHMETIC_PATTERN, re.IGNORECASE)
_OPERATORS: dict[type[ast.operator], Callable[[float, float], float]] = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.Mod: operator.mod,
    ast.Pow: operator.pow,
}


@dataclass
class ToolResult:
    ok: bool
    output: str
    citations: list[Citation] = field(default_factory=list)
    chunks: list[ScoredChunk] = field(default_factory=list)


class Tool(Protocol):
    name: str
    description: str

    def run(self, argument: str, principal: UserPrincipal) -> ToolResult: ...


class SearchKnowledgeTool:
    name = "search_knowledge"
    description = "Hybrid search + grounded answer over documents the caller may read."

    def __init__(self, engine: EnterpriseRAGOrchestrator) -> None:
        self._engine = engine

    def run(self, argument: str, principal: UserPrincipal) -> ToolResult:
        response = self._engine.query(argument, principal=principal, use_cache=False)
        abstained = response.answer.startswith("INSUFFICIENT_CONTEXT")
        blocked = response.answer.startswith("SECURITY_POLICY_BLOCK")
        return ToolResult(
            ok=not (abstained or blocked),
            output=response.answer,
            citations=response.citations,
            chunks=response.retrieved_chunks,
        )


class GraphLookupTool:
    name = "graph_lookup"
    description = "Personalized-PageRank entities related to the question (authorized subgraph)."

    def __init__(self, engine: EnterpriseRAGOrchestrator) -> None:
        self._engine = engine

    def run(self, argument: str, principal: UserPrincipal) -> ToolResult:
        chunks, entities = self._engine.graph_rag.retrieve_graph_context(
            argument, principal, top_k=3
        )
        return ToolResult(ok=bool(entities), output=", ".join(entities) or "no entities", chunks=chunks)


def _evaluate(node: ast.AST) -> float:
    if isinstance(node, ast.Expression):
        return _evaluate(node.body)
    if isinstance(node, ast.Constant) and isinstance(node.value, int | float):
        return float(node.value)
    if isinstance(node, ast.BinOp) and type(node.op) in _OPERATORS:
        return _OPERATORS[type(node.op)](_evaluate(node.left), _evaluate(node.right))
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub):
        return -_evaluate(node.operand)
    raise ValueError("unsupported expression")


class CalculatorTool:
    name = "calculator"
    description = "Exact arithmetic. Never lets the model do maths in its head."

    def run(self, argument: str, principal: UserPrincipal) -> ToolResult:
        match = _ARITHMETIC.match(argument)
        expression = (match.group("expr") if match else argument).strip()
        if len(expression) > CALCULATOR_MAX_EXPRESSION_LENGTH:
            return ToolResult(False, "expression too long")
        try:
            value = _evaluate(ast.parse(expression, mode="eval"))
        except (ValueError, SyntaxError, ZeroDivisionError, OverflowError) as error:
            return ToolResult(False, f"cannot evaluate: {error}")
        return ToolResult(True, f"{expression} = {value:g}")


class ToolRegistry:
    def __init__(self, tools: list[Tool]) -> None:
        self._tools = {tool.name: tool for tool in tools}

    def get(self, name: str) -> Tool:
        if name not in self._tools:
            raise KeyError(f"unknown tool: {name}")
        return self._tools[name]

    def describe(self) -> dict[str, str]:
        return {name: tool.description for name, tool in self._tools.items()}
