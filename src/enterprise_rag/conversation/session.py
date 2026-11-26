"""Conversation memory bound to the identity that created it."""

import uuid
from collections import deque
from dataclasses import dataclass, field

from enterprise_rag.constants import CONVERSATION_MAX_TURNS
from enterprise_rag.domain.models import UserPrincipal


@dataclass(frozen=True)
class Turn:
    question: str
    standalone_question: str
    answer: str


@dataclass
class ConversationSession:
    session_id: str
    principal_id: str
    tenant_id: str
    turns: deque[Turn] = field(default_factory=lambda: deque(maxlen=CONVERSATION_MAX_TURNS))

    def add(self, turn: Turn) -> None:
        self.turns.append(turn)


class SessionStore:
    """In-memory store. A session id alone is NOT a credential: every access re-checks identity.

    Sessions hold earlier questions and answers, which may quote documents the original user
    was allowed to read. Letting another user replay a session would bypass document access
    control through the back door.
    """

    def __init__(self) -> None:
        self._sessions: dict[str, ConversationSession] = {}

    def create(self, principal: UserPrincipal) -> ConversationSession:
        session = ConversationSession(uuid.uuid4().hex, principal.principal_id, principal.tenant_id)
        self._sessions[session.session_id] = session
        return session

    def get(self, session_id: str, principal: UserPrincipal) -> ConversationSession:
        session = self._sessions.get(session_id)
        owner_matches = (
            session is not None
            and session.principal_id == principal.principal_id
            and session.tenant_id == principal.tenant_id
        )
        if session is None or not owner_matches:
            # Same error for "missing" and "not yours": never confirm another user's session.
            raise KeyError(session_id)
        return session

    def delete(self, session_id: str, principal: UserPrincipal) -> None:
        self.get(session_id, principal)
        del self._sessions[session_id]
