"""Zero-Trust RBAC & Tenant Isolation Policy Engine."""

from enterprise_rag.constants import ROLE_ADMIN, VALID_CLASSIFICATIONS
from enterprise_rag.domain.models import AccessControlPolicy, Chunk, UserPrincipal


class RBACPolicyEngine:
    """Evaluates document-level tenant isolation and role-based access control.

    Enterprise invariant: Always filter candidate sets BEFORE top-K scoring so
    unauthorized high-similarity chunks never starve authorized results.
    """

    @staticmethod
    def is_authorized(principal: UserPrincipal, policy: AccessControlPolicy) -> bool:
        if principal.tenant_id != policy.tenant_id:
            return False
        if policy.classification not in VALID_CLASSIFICATIONS:
            return False
        if ROLE_ADMIN in principal.roles:
            return True
        return bool(principal.roles & policy.allowed_roles)

    @classmethod
    def filter_chunks(cls, chunks: list[Chunk], principal: UserPrincipal) -> list[Chunk]:
        return [chunk for chunk in chunks if cls.is_authorized(principal, chunk.acl)]
