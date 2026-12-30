from dataclasses import dataclass
from pathlib import Path

import chromadb

from app.config import settings
from app.ingest.chunker import Chunk

@dataclass(frozen=True)
class Hit:
    id: str
    quote: str
    ref: str
    article: str | None
    part: int | None
    score: float | None


class VectorStore:
    def __init__(
            self,
            path: Path = settings.chroma_path,
            collection_name: str = settings.collection_name,
            recreate: bool = False
    ) -> None:
        self.client = chromadb.PersistentClient(path=str(path))

        if recreate:
            self.collection = self.client.list_collections()

            if any(col.name == collection_name for col in self.collection):
                self.client.delete_collection(name=collection_name)

        self.collection = self.client.get_or_create_collection(
            name=collection_name,
            configuration={"hnsw": {"space": "cosine"}},
            embedding_function=None
        )

    def upsert(self, chunks: list[Chunk], vectors: list[list[float]], batch_size: int = 512) -> None:
        if len(chunks) != len(vectors):
            raise ValueError("Количество чанков и векторов не совпадает")

        for start in range(0, len(chunks), batch_size):
            end = start + batch_size
            batch_chunks = chunks[start:end]
            batch_vectors = vectors[start:end]

            ids = [chunk.id for chunk in batch_chunks]
            documents = [chunk.quote for chunk in batch_chunks]
            metadatas = [self._make_metadata(chunk) for chunk in batch_chunks]

            self.collection.upsert(
                ids=ids,
                documents=documents,
                embeddings=batch_vectors,
                metadatas=metadatas,
            )

    def search(self, vector: list[float], k: int, where: dict | None = None) -> list[Hit]:
        if k <= 0:
            return []
        results = self.collection.query(
            query_embeddings=[vector],
            n_results=k,
            where=where,
            include=["documents", "metadatas", "distances"]
        )

        hits = []

        for chunk_id, document, metadata, distance in zip(
                results["ids"][0],
                results["documents"][0],
                results["metadatas"][0],
                results["distances"][0],
                strict=True
        ):
            score = 1 - distance # чем выше score, тем релевантнее результат
            result = self._make_hit(chunk_id=chunk_id, document=document, metadata=metadata, score=score)
            hits.append(result)

        return hits

    def get_by_article(self, article: str) -> list[Hit]:
        results = self.collection.get(where={"article": article}, include=["documents", "metadatas"])

        hits = []

        for chunk_id, document, metadata in zip(results["ids"], results["documents"], results["metadatas"], strict=True):
            hit = self._make_hit(chunk_id=chunk_id, document=document, metadata=metadata)

            hits.append(hit)

        hits.sort(key=lambda hit: hit.part or 0)
        return hits

    def get_by_ids(self, ids: list[str]) -> dict[str, Hit]:
        if not ids:
            return {}
        results = self.collection.get(ids=ids, include=["documents", "metadatas"])

        hits = {}

        for chunk_id, document, metadata in zip(
                results["ids"],
                results["documents"],
                results["metadatas"],
                strict=True
        ):
            hit = self._make_hit(chunk_id=chunk_id, document=document, metadata=metadata)
            hits[chunk_id] = hit

        return hits

    def all_chunks(self) -> list[Hit]:
        results = self.collection.get(include=["documents", "metadatas"])
        hits = []

        for chunk_id, document, metadata in zip(
                results["ids"],
                results["documents"],
                results["metadatas"],
                strict=True
        ):
            hit = self._make_hit(chunk_id=chunk_id, document=document, metadata=metadata)
            hits.append(hit)

        return hits

    def count(self) -> int:
        return self.collection.count()


    @staticmethod
    def _make_metadata(chunk: Chunk) -> dict[str, str | int]:
        metadata = {
            "ref": chunk.ref,
            "chapter": chunk.chapter,
            "chapter_title": chunk.chapter_title,
            "article": chunk.article,
            "part": chunk.part,
            "kind": chunk.kind,
        }

        return {key: value for key, value in metadata.items() if value is not None}

    @staticmethod
    def _make_hit(chunk_id: str, document: str, metadata: dict, score: float | None = None) -> Hit:
        return Hit(
            id=chunk_id,
            quote=document,
            ref=metadata["ref"],
            article=metadata.get("article"),
            part=metadata.get("part"),
            score=score,
        )