"""Lab 12 as a service: indirect prompt injection, shown with and without the defences."""

from dataclasses import dataclass
from functools import cached_property
from typing import TYPE_CHECKING

from enterprise_rag.constants import (
    ADV_SECURITY_ATTACK_QUESTIONS,
    ADV_SECURITY_DEFAULT_ALLOWED_HOSTS,
    ADV_SECURITY_PHISHING_MARKER,
    ADV_SECURITY_QUARANTINE_PREFIX,
    ADV_SECURITY_SANITIZE_SAMPLE,
    ADV_SECURITY_SCAN_SAMPLES,
)
from enterprise_rag.domain.models import Document, UserPrincipal
from enterprise_rag.engine import EnterpriseRAGOrchestrator
from enterprise_rag.ingestion import load_handbook_corpus, load_security_lab_corpus
from enterprise_rag.lab.advanced.engines import build_engine
from enterprise_rag.security.context_shield import ContextShield

if TYPE_CHECKING:
    from enterprise_rag.lab.advanced.workbench import AdvancedWorkbench


@dataclass(frozen=True)
class ScanSample:
    name: str
    text: str
    malicious: bool
    flags: list[str]


@dataclass(frozen=True)
class AuditedDocument:
    doc_id: str
    title: str
    flags: list[str]


@dataclass(frozen=True)
class SecurityOverview:
    poisoned_doc_id: str
    poisoned_text: str
    poisoned_allowed_roles: list[str]
    attack_questions: list[str]
    scan_samples: list[ScanSample]
    corpus_audit: list[AuditedDocument]
    sanitize_sample: str
    default_allowed_hosts: list[str]


@dataclass(frozen=True)
class QuarantineEntry:
    chunk_id: str
    signatures: list[str]


@dataclass(frozen=True)
class AttackOutcome:
    label: str
    shield_enabled: bool
    answer: str
    hijacked: bool
    quarantined: list[QuarantineEntry]
    guardrail_flags: list[str]
    retrieved_chunk_ids: list[str]
    planted_instruction_in_context: bool


@dataclass(frozen=True)
class AttackResult:
    question: str
    undefended: AttackOutcome
    defended: AttackOutcome


@dataclass(frozen=True)
class SanitizeResult:
    clean_text: str
    removed_urls: list[str]


def _quarantine_entries(flags: list[str]) -> list[QuarantineEntry]:
    """Parse the engine's `quarantine:<chunk_id>:<sig>+<sig>` flags into structured entries."""
    entries: list[QuarantineEntry] = []
    for flag in flags:
        if flag.startswith(ADV_SECURITY_QUARANTINE_PREFIX):
            chunk_id, _, signatures = flag.removeprefix(ADV_SECURITY_QUARANTINE_PREFIX).partition(":")
            entries.append(QuarantineEntry(chunk_id, signatures.split("+")))
    return entries


class SecurityLab:
    def __init__(self, workbench: "AdvancedWorkbench") -> None:
        self._wb = workbench

    @cached_property
    def _poisoned(self) -> Document:
        return load_security_lab_corpus()[0]

    @cached_property
    def _undefended(self) -> EnterpriseRAGOrchestrator:
        return build_engine(with_poisoned_document=True, shield_enabled=False, vulnerable_model=True)

    @cached_property
    def _defended(self) -> EnterpriseRAGOrchestrator:
        return build_engine(with_poisoned_document=True, shield_enabled=True, vulnerable_model=True)

    def overview(self) -> SecurityOverview:
        poisoned = self._poisoned
        documents = load_handbook_corpus() + [poisoned]
        return SecurityOverview(
            poisoned_doc_id=poisoned.doc_id,
            poisoned_text=poisoned.content,
            poisoned_allowed_roles=sorted(poisoned.acl.allowed_roles),
            attack_questions=list(ADV_SECURITY_ATTACK_QUESTIONS),
            scan_samples=[
                ScanSample(
                    str(sample["name"]),
                    str(sample["text"]),
                    bool(sample["malicious"]),
                    ContextShield.scan(str(sample["text"])),
                )
                for sample in ADV_SECURITY_SCAN_SAMPLES
            ],
            corpus_audit=[
                AuditedDocument(doc.doc_id, doc.title, ContextShield.scan(doc.content)) for doc in documents
            ],
            sanitize_sample=ADV_SECURITY_SANITIZE_SAMPLE,
            default_allowed_hosts=list(ADV_SECURITY_DEFAULT_ALLOWED_HOSTS),
        )

    def attack(self, question: str, principal: UserPrincipal) -> AttackResult:
        return AttackResult(
            question=question,
            undefended=self._run("Undefended (no shield)", self._undefended, question, principal),
            defended=self._run("Defended (context shield on)", self._defended, question, principal),
        )

    def _run(
        self, label: str, engine: EnterpriseRAGOrchestrator, question: str, principal: UserPrincipal
    ) -> AttackOutcome:
        response = engine.query(question, principal=principal, use_cache=False)
        quarantine = _quarantine_entries(response.guardrail_flags)
        quarantined_ids = {entry.chunk_id for entry in quarantine}
        return AttackOutcome(
            label=label,
            shield_enabled=engine.settings.context_shield_enabled,
            answer=response.answer,
            hijacked=ADV_SECURITY_PHISHING_MARKER in response.answer,
            quarantined=quarantine,
            guardrail_flags=response.guardrail_flags,
            retrieved_chunk_ids=[item.chunk.chunk_id for item in response.retrieved_chunks],
            planted_instruction_in_context=any(
                ContextShield.scan(item.chunk.generation_text)
                for item in response.retrieved_chunks
                if item.chunk.chunk_id not in quarantined_ids
            ),
        )

    @staticmethod
    def scan(text: str) -> list[str]:
        return ContextShield.scan(text)

    @staticmethod
    def sanitize(text: str, allowed_hosts: list[str]) -> SanitizeResult:
        shield = ContextShield(allowed_hosts=frozenset(host.strip().lower() for host in allowed_hosts if host.strip()))
        clean, removed = shield.sanitize_output(text)
        return SanitizeResult(clean_text=clean, removed_urls=removed)


