import re

from app.search.embedder import Embedder
from app.search.store import VectorStore, Hit


class Retriever:
    def __init__(self, embedder: Embedder, store: VectorStore):
        self.embedder = embedder
        self.store = store

    def search(self, query: str, k: int) -> list[Hit]:
        query = self._expand_query(query)
        vector = self.embedder.embed_query(query)
        return self.store.search(vector=vector, k=k)


    @staticmethod
    def _expand_query(query: str) -> str:
        normal_query = query.strip().lower()
        if re.search(r"\bсколько\s+длится\s+срок\s+полномочий\b", normal_query):
            return f"{query} (сколько лет)"
        return query
