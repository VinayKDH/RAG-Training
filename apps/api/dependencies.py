"""Dependency injection: orchestrator singleton, principal resolution, lab-mode gate."""

from functools import lru_cache
from typing import Annotated

from fastapi import Depends, Header, HTTPException, status

from enterprise_rag import EnterpriseRAGOrchestrator, UserPrincipal
from enterprise_rag.constants import (
    DEFAULT_PRINCIPAL_ID,
    DEFAULT_TENANT_ID,
    ERROR_LAB_DISABLED,
    HEADER_TENANT_ID,
    HEADER_USER_ID,
    HEADER_USER_ROLES,
    ROLE_ADMIN,
    ROLE_PUBLIC,
)
from enterprise_rag.ingestion import load_enterprise_corpus
from enterprise_rag.lab import ChunkingExplorer, RetrievalComparator
from enterprise_rag.lab.advanced import AdvancedWorkbench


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
    """Extract caller security context from enterprise API Gateway identity headers.

    In production these headers MUST be set by a trusted gateway after authentication.
    """
    parsed_roles = frozenset(r.strip() for r in x_user_roles.split(",") if r.strip())
    return UserPrincipal(
        principal_id=x_user_id,
        tenant_id=x_tenant_id,
        roles=parsed_roles or frozenset({ROLE_PUBLIC}),
    )


OrchestratorDep = Annotated[EnterpriseRAGOrchestrator, Depends(get_orchestrator)]
PrincipalDep = Annotated[UserPrincipal, Depends(resolve_principal)]


def require_lab_mode(orchestrator: OrchestratorDep) -> None:
    """Hide the learner sandbox entirely (404) unless RAG_LAB_MODE is enabled."""
    if not orchestrator.settings.lab_mode:
        raise HTTPException(status.HTTP_404_NOT_FOUND, detail=ERROR_LAB_DISABLED)


def require_admin(principal: PrincipalDep) -> UserPrincipal:
    """Writers must hold the admin role."""
    if ROLE_ADMIN not in principal.roles:
        raise HTTPException(status.HTTP_403_FORBIDDEN, detail="Admin role required.")
    return principal


AdminDep = Annotated[UserPrincipal, Depends(require_admin)]


def get_retrieval_comparator(orchestrator: OrchestratorDep) -> RetrievalComparator:
    return RetrievalComparator(orchestrator)


def get_chunking_explorer(orchestrator: OrchestratorDep) -> ChunkingExplorer:
    return ChunkingExplorer(orchestrator.embedder)


ComparatorDep = Annotated[RetrievalComparator, Depends(get_retrieval_comparator)]
ExplorerDep = Annotated[ChunkingExplorer, Depends(get_chunking_explorer)]


@lru_cache(maxsize=1)
def get_workbench() -> AdvancedWorkbench:
    """Isolated, lazily built state for the advanced labs (never touches the main engine)."""
    return AdvancedWorkbench()


WorkbenchDep = Annotated[AdvancedWorkbench, Depends(get_workbench)]
