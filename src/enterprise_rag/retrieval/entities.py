"""Lightweight entity extraction and pronoun resolution shared by agents and chat memory."""

import re
from collections.abc import Sequence

from enterprise_rag.constants import (
    ENTITY_PATTERNS,
    PLURAL_POSSESSIVE_PRONOUN_PATTERN,
    PLURAL_PRONOUN_PATTERN,
    PLURAL_REFERENCE_JOINER,
    POSSESSIVE_PRONOUN_PATTERN,
    PRONOUN_PATTERN,
)

_ENTITY_REGEXES = [re.compile(p) for p in ENTITY_PATTERNS]
_POSSESSIVE = re.compile(POSSESSIVE_PRONOUN_PATTERN, re.IGNORECASE)
_PRONOUN = re.compile(PRONOUN_PATTERN, re.IGNORECASE)
_PLURAL_POSSESSIVE = re.compile(PLURAL_POSSESSIVE_PRONOUN_PATTERN, re.IGNORECASE)
_PLURAL = re.compile(PLURAL_PRONOUN_PATTERN, re.IGNORECASE)


def extract_entities(text: str) -> list[str]:
    """Return distinct service names, acronyms and policy ids in order of appearance."""
    found: list[tuple[int, str]] = []
    for regex in _ENTITY_REGEXES:
        found.extend((m.start(), m.group(0)) for m in regex.finditer(text))
    ordered: list[str] = []
    for _, entity in sorted(found):
        if entity not in ordered:
            ordered.append(entity)
    return ordered


def has_pronoun(text: str) -> bool:
    return bool(_POSSESSIVE.search(text) or _PRONOUN.search(text))


def resolve_pronouns(text: str, entity: str) -> str:
    """Replace 'its/their' with `entity's` and 'it/they/that/this' with `entity`."""
    resolved = _POSSESSIVE.sub(f"{entity}'s", text)
    return _PRONOUN.sub(entity, resolved)


def has_plural_pronoun(text: str) -> bool:
    return bool(_PLURAL_POSSESSIVE.search(text) or _PLURAL.search(text))


def resolve_plural_pronouns(text: str, entities: Sequence[str]) -> str:
    """Replace 'they/them/their' with "A and B" (needs at least two entities, else unchanged).

    Mapping a plural pronoun onto a single entity would silently change the question's
    meaning ("how do they compare?" needs both things), so with fewer than two candidates we
    leave the text alone and let the caller ask for clarification instead of guessing.
    """
    if len(entities) < 2:
        return text
    joined = PLURAL_REFERENCE_JOINER.join(entities)
    return _PLURAL.sub(joined, _PLURAL_POSSESSIVE.sub(f"{joined}'s", text))
