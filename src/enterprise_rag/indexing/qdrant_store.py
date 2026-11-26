"""Production Qdrant Vector Store Adapter with Payload-level RBAC Filtering."""

import uuid

import numpy as np
from numpy.typing import NDArray

from enterprise_rag.constants import (
    DEFAULT_QDRANT_COLLECTION,
    DEFAULT_QDRANT_URL,
    ROLE_ADMIN,
)
from enterprise_rag.domain.models import AccessControlPolicy, Chunk, ScoredChunk, UserPrincipal


class QdrantVectorStore:
    """Adapter for Dockerized/Cloud Qdrant using native HNSW + Payload Filter indexes."""

    def __init__(
        self,
        dimension: int,
        url: str = DEFAULT_QDRANT_URL,
        collection_name: str = DEFAULT_QDRANT_COLLECTION,
    ) -> None:
        from qdrant_client import QdrantClient
        from qdrant_client.models import Distance, VectorParams

        self._client = QdrantClient(url=url)
        self._collection = collection_name
        existing = {c.name for c in self._client.get_collections().collections}
        if collection_name not in existing:
            self._client.create_collection(
                collection_name=collection_name,
                vectors_config=VectorParams(size=dimension, distance=Distance.COSINE),
            )

    def upsert(self, chunks: list[Chunk], embeddings: NDArray[np.float32]) -> None:
        from qdrant_client.models import PointStruct

        points = [
            PointStruct(
                id=str(uuid.uuid5(uuid.NAMESPACE_DNS, chunk.chunk_id)),
                vector=embeddings[idx].tolist(),
                payload={
                    "chunk_id": chunk.chunk_id,
                    "doc_id": chunk.doc_id,
                    "title": chunk.title,
                    "content": chunk.content,
                    "contextualized_content": chunk.contextualized_content,
                    "section_path": chunk.section_path,
                    "tenant_id": chunk.acl.tenant_id,
                    "classification": chunk.acl.classification,
                    "allowed_roles": sorted(chunk.acl.allowed_roles),
                    "parent_chunk_id": chunk.parent_chunk_id,
                    "parent_content": chunk.parent_content,
                },
            )
            for idx, chunk in enumerate(chunks)
        ]
        self._client.upsert(collection_name=self._collection, points=points)

    def search(
        self,
        query_vector: NDArray[np.float32],
        principal: UserPrincipal,
        top_k: int,
    ) -> list[ScoredChunk]:
        from qdrant_client.models import FieldCondition, Filter, MatchAny, MatchValue

        must_conditions = [
            FieldCondition(key="tenant_id", match=MatchValue(value=principal.tenant_id))
        ]
        if ROLE_ADMIN not in principal.roles:
            must_conditions.append(
                FieldCondition(
                    key="allowed_roles",
                    match=MatchAny(any=sorted(principal.roles)),
                )
            )

        response = self._client.query_points(
            collection_name=self._collection,
            query=query_vector.tolist(),
            query_filter=Filter(must=must_conditions),
            limit=top_k,
            with_payload=True,
        )
        results: list[ScoredChunk] = []
        for hit in response.points:
            p = hit.payload or {}
            chunk = Chunk(
                chunk_id=p["chunk_id"],
                doc_id=p["doc_id"],
                title=p["title"],
                content=p["content"],
                contextualized_content=p["contextualized_content"],
                section_path=p["section_path"],
                acl=AccessControlPolicy(
                    tenant_id=p["tenant_id"],
                    classification=p["classification"],
                    allowed_roles=frozenset(p.get("allowed_roles", [])),
                ),
                parent_chunk_id=p.get("parent_chunk_id"),
                parent_content=p.get("parent_content"),
            )
            results.append(
                ScoredChunk(
                    chunk=chunk,
                    score=float(hit.score),
                    channel="qdrant_dense",
                    dense_score=float(hit.score),
                )
            )
        return results

    def delete_document(self, doc_id: str) -> None:
        from qdrant_client.models import FieldCondition, Filter, FilterSelector, MatchValue

        self._client.delete(
            collection_name=self._collection,
            points_selector=FilterSelector(
                filter=Filter(
                    must=[FieldCondition(key="doc_id", match=MatchValue(value=doc_id))]
                )
            ),
        )

    def count(self) -> int:
        return int(self._client.count(collection_name=self._collection).count)
