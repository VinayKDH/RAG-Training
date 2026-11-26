"""Labs 09-10 as services: the budgeted agent loop and identity-bound conversational RAG."""

from dataclasses import dataclass
from functools import cached_property
from typing import TYPE_CHECKING

from enterprise_rag.agentic.controller import AgenticRAGController, AgentRun
from enterprise_rag.agentic.reflection import ReflectionTokens
from enterprise_rag.conversation import ConversationalRAG
from enterprise_rag.domain.models import Citation, UserPrincipal

if TYPE_CHECKING:
    from enterprise_rag.lab.advanced.workbench import AdvancedWorkbench


@dataclass(frozen=True)
class ChatResult:
    session_id: str
    question: str
    standalone_question: str
    rewritten: bool
    answer: str
    citations: list[Citation]
    memory: list[dict[str, str]]


class AgentLab:
    def __init__(self, workbench: "AdvancedWorkbench") -> None:
        self._wb = workbench

    @cached_property
    def _conversation(self) -> ConversationalRAG:
        return ConversationalRAG(self._wb.engine)

    def run_agent(self, question: str, principal: UserPrincipal, max_tool_calls: int) -> AgentRun:
        controller = AgenticRAGController(self._wb.engine, max_tool_calls=max_tool_calls)
        return controller.run(question, principal)

    def chat(self, question: str, principal: UserPrincipal, session_id: str | None) -> ChatResult:
        """Ask inside a session. Raises `KeyError` for unknown OR foreign sessions (same error)."""
        conversation = self._conversation
        active_id = session_id or conversation.start(principal)
        turn = conversation.ask(active_id, question, principal)
        session = conversation.sessions.get(active_id, principal)
        return ChatResult(
            session_id=active_id,
            question=question,
            standalone_question=turn.standalone_question,
            rewritten=turn.standalone_question.strip() != question.strip(),
            answer=turn.response.answer,
            citations=turn.response.citations,
            memory=[
                {"question": t.question, "standalone_question": t.standalone_question, "answer": t.answer}
                for t in session.turns
            ],
        )


__all__ = ["AgentLab", "AgentRun", "ChatResult", "ReflectionTokens"]
