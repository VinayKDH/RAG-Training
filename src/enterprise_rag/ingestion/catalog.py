"""Document catalog: what is indexed, under which access policy (powers admin/learner views)."""

from dataclasses import dataclass

from enterprise_rag.domain.models import AccessControlPolicy, Chunk, Document, UserPrincipal
from enterprise_rag.security.rbac import RBACPolicyEngine


@dataclass(frozen=True)
class DocumentRecord:
    doc_id: str
    title: str
    acl: AccessControlPolicy
    chunk_count: int
    content: str  # PII-redacted body, identical to what was indexed

    @property
    def char_count(self) -> int:
        return len(self.content)


class DocumentCatalog:
    """In-memory registry of indexed documents, kept in sync by the orchestrator."""

    def __init__(self) -> None:
        self._records: dict[str, DocumentRecord] = {}

    def register(self, document: Document, sanitized_content: str, chunks: list[Chunk]) -> None:
        self._records[document.doc_id] = DocumentRecord(
            doc_id=document.doc_id,
            title=document.title,
            acl=document.acl,
            chunk_count=sum(1 for c in chunks if c.doc_id == document.doc_id),
            content=sanitized_content,
        )

    def remove(self, doc_id: str) -> None:
        self._records.pop(doc_id, None)

    def get(self, doc_id: str) -> DocumentRecord | None:
        return self._records.get(doc_id)

    def get_readable(self, doc_id: str, principal: UserPrincipal) -> DocumentRecord | None:
        """Return the record only if the caller may read it (hides existence otherwise)."""
        record = self._records.get(doc_id)
        if record is None or not RBACPolicyEngine.is_authorized(principal, record.acl):
            return None
        return record

    def all_records(self) -> list[DocumentRecord]:
        return sorted(self._records.values(), key=lambda r: r.doc_id)

    def readable_by(self, principal: UserPrincipal) -> list[DocumentRecord]:
        """Only documents the caller is authorized to see; titles of others stay hidden."""
        return [r for r in self.all_records() if RBACPolicyEngine.is_authorized(principal, r.acl)]
