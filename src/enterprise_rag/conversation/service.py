"""Conversational RAG facade: session -> rewrite -> guarded retrieval -> remember."""

from dataclasses import dataclass

from enterprise_rag.conversation.rewriter import HistoryAwareRewriter
from enterprise_rag.conversation.session import SessionStore, Turn
from enterprise_rag.domain.models import RAGResponse, UserPrincipal
from enterprise_rag.engine import EnterpriseRAGOrchestrator


@dataclass(frozen=True)
class ConversationTurnResult:
    session_id: str
    standalone_question: str
    response: RAGResponse


class ConversationalRAG:
    """Adds memory *around* the engine without weakening any of its guarantees.

    The rewritten question goes through the normal guarded path, so guardrails, RBAC and
    the tenant cache all still apply. History is only used to build a better query.
    """

    def __init__(
        self,
        engine: EnterpriseRAGOrchestrator,
        store: SessionStore | None = None,
        rewriter: HistoryAwareRewriter | None = None,
    ) -> None:
        self._engine = engine
        self.sessions = store or SessionStore()
        self._rewriter = rewriter or HistoryAwareRewriter()

    def start(self, principal: UserPrincipal) -> str:
        return self.sessions.create(principal).session_id

    def ask(self, session_id: str, question: str, principal: UserPrincipal) -> ConversationTurnResult:
        session = self.sessions.get(session_id, principal)
        standalone = self._rewriter.rewrite(question, session.turns)
        response = self._engine.query(standalone, principal=principal)
        session.add(Turn(question, standalone, response.answer))
        return ConversationTurnResult(session_id, standalone, response)
