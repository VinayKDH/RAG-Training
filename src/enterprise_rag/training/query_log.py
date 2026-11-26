"""Turn a query log (what users asked, what they found useful) into training pairs.

Production systems mine this from click-through or "was this helpful" feedback. Each entry
names a piece of *evidence text* the user needed; it is matched to the indexed chunk that
contains it, which becomes the positive example for that query.
"""

import json
from dataclasses import dataclass
from pathlib import Path

from enterprise_rag.constants import ADAPTER_TRAIN_PER_TOPIC, DEFAULT_ENCODING, QUERY_LOG_FILENAME
from enterprise_rag.domain.models import Chunk


@dataclass(frozen=True)
class LoggedQuery:
    query: str
    chunk_id: str
    unseen_topic: bool


@dataclass(frozen=True)
class QueryLogSplit:
    """`seen_test` = new phrasings of trained topics; `unseen_test` = topics never trained."""

    train: list[LoggedQuery]
    seen_test: list[LoggedQuery]
    unseen_test: list[LoggedQuery]


def load_query_log(corpus_dir: Path, chunks: list[Chunk]) -> list[LoggedQuery]:
    raw = json.loads((corpus_dir / QUERY_LOG_FILENAME).read_text(encoding=DEFAULT_ENCODING))
    entries: list[LoggedQuery] = []
    for item in raw:
        match = next((c for c in chunks if item["evidence"] in c.content), None)
        if match is None:
            raise ValueError(f"no indexed chunk contains evidence: {item['evidence']!r}")
        entries.append(LoggedQuery(item["query"], match.chunk_id, bool(item["unseen_topic"])))
    return entries


def split_query_log(
    entries: list[LoggedQuery], train_per_topic: int = ADAPTER_TRAIN_PER_TOPIC
) -> QueryLogSplit:
    """First `train_per_topic` phrasings of each seen topic train; the rest test generalisation."""
    by_topic: dict[str, list[LoggedQuery]] = {}
    for entry in entries:
        by_topic.setdefault(entry.chunk_id, []).append(entry)
    train: list[LoggedQuery] = []
    seen_test: list[LoggedQuery] = []
    unseen_test: list[LoggedQuery] = []
    for topic_entries in by_topic.values():
        if topic_entries[0].unseen_topic:
            unseen_test.extend(topic_entries)
        else:
            train.extend(topic_entries[:train_per_topic])
            seen_test.extend(topic_entries[train_per_topic:])
    return QueryLogSplit(train, seen_test, unseen_test)
