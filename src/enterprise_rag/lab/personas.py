"""Typed access to the persona catalog."""

from dataclasses import dataclass

from enterprise_rag.constants import LAB_DEFAULT_PERSONA_ID, LAB_PERSONAS
from enterprise_rag.domain.models import UserPrincipal


@dataclass(frozen=True)
class Persona:
    persona_id: str
    label: str
    description: str
    tenant_id: str
    roles: tuple[str, ...]

    def to_principal(self) -> UserPrincipal:
        return UserPrincipal(
            principal_id=self.persona_id,
            tenant_id=self.tenant_id,
            roles=frozenset(self.roles),
        )


def list_personas() -> list[Persona]:
    return [
        Persona(
            persona_id=str(p["persona_id"]),
            label=str(p["label"]),
            description=str(p["description"]),
            tenant_id=str(p["tenant_id"]),
            roles=tuple(p["roles"]),  # type: ignore[arg-type]
        )
        for p in LAB_PERSONAS
    ]


def default_persona_id() -> str:
    return LAB_DEFAULT_PERSONA_ID
