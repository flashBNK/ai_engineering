from typing import Annotated

from fastapi import Request, Depends

from app.search.embedder import Embedder
from app.search.retriever import Retriever
from app.search.store import VectorStore


def get_embedder(request: Request) -> Embedder:
    return request.app.state.embedder

def get_store(request: Request) -> VectorStore:
    return request.app.state.store

StoreDep = Annotated[VectorStore, Depends(get_store)]
EmbedderDep = Annotated[Embedder, Depends(get_embedder)]

def get_retriever(
        embedder: EmbedderDep,
        store: StoreDep
) -> Retriever:
    return Retriever(embedder=embedder, store=store)

RetrieverDep = Annotated[Retriever, Depends(get_retriever)]
