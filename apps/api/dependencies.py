"""Dependency Injection & Header-based Zero-Trust Principal Resolution."""

from functools import lru_cache
from typing import Annotated

from fastapi import Header

from enterprise_rag import EnterpriseRAGOrchestrator, UserPrincipal
from enterprise_rag.constants import (
    DEFAULT_PRINCIPAL_ID,
    DEFAULT_TENANT_ID,
    HEADER_TENANT_ID,
    HEADER_USER_ID,
    HEADER_USER_ROLES,
    ROLE_PUBLIC,
)
from enterprise_rag.ingestion import load_enterprise_corpus


@lru_cache(maxsize=1)
def get_orchestrator() -> EnterpriseRAGOrchestrator:
    """Initialize singleton orchestrator pre-loaded with the reference enterprise corpus."""
    orchestrator = EnterpriseRAGOrchestrator()
    orchestrator.ingest(load_enterprise_corpus())
    return orchestrator


def resolve_principal(
    x_tenant_id: Annotated[str, Header(alias=HEADER_TENANT_ID)] = DEFAULT_TENANT_ID,
    x_user_id: Annotated[str, Header(alias=HEADER_USER_ID)] = DEFAULT_PRINCIPAL_ID,
    x_user_roles: Annotated[str, Header(alias=HEADER_USER_ROLES)] = ROLE_PUBLIC,
) -> UserPrincipal:
    """Extract caller security context from enterprise API Gateway identity headers."""
    parsed_roles = frozenset(r.strip() for r in x_user_roles.split(",") if r.strip())
    return UserPrincipal(
        principal_id=x_user_id,
        tenant_id=x_tenant_id,
        roles=parsed_roles or frozenset({ROLE_PUBLIC}),
    )
