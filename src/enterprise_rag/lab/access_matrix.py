"""Persona x document access matrix: makes RBAC / tenant isolation visible to learners."""

from dataclasses import dataclass

from enterprise_rag.ingestion.catalog import DocumentCatalog
from enterprise_rag.lab.personas import Persona
from enterprise_rag.security.rbac import RBACPolicyEngine


@dataclass(frozen=True)
class AccessMatrixRow:
    doc_id: str
    title: str
    tenant_id: str
    classification: str
    allowed_roles: list[str]
    access: dict[str, bool]  # persona_id -> may read


def build_access_matrix(catalog: DocumentCatalog, personas: list[Persona]) -> list[AccessMatrixRow]:
    principals = {p.persona_id: p.to_principal() for p in personas}
    return [
        AccessMatrixRow(
            doc_id=record.doc_id,
            title=record.title,
            tenant_id=record.acl.tenant_id,
            classification=record.acl.classification,
            allowed_roles=sorted(record.acl.allowed_roles),
            access={
                pid: RBACPolicyEngine.is_authorized(principal, record.acl)
                for pid, principal in principals.items()
            },
        )
        for record in catalog.all_records()
    ]
