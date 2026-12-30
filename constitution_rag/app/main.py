from collections import Counter
from contextlib import asynccontextmanager
from time import perf_counter
from typing import Annotated

from fastapi import FastAPI, HTTPException, status, Query

from app.config import settings
from app.deps import RetrieverDep, StoreDep
from app.ingest.chunker import chunker_units
from app.ingest.loader import load_text
from app.ingest.parser import parse_unit
from app.schemas import SearchResponse, Citation
from app.search.embedder import Embedder
from app.search.retriever import Retriever
from app.search.store import VectorStore


@asynccontextmanager
async def lifespan(app: FastAPI):
    app.state.embedder = Embedder()
    app.state.store = VectorStore()

    try:
        yield
    finally:
        app.state.embedder.embed_query_cached.cache_clear()
        del app.state.store
        del app.state.embedder

app = FastAPI(title="Constitution RAG", version="0.1.0", lifespan=lifespan)

@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok", "collection": settings.collection_name}

@app.get("/get_data")
def get_data() -> dict[str, str]:
    return {"constitution": load_text(settings.source_path)}

@app.get("/get_units")
def get_units() -> dict:
    units = parse_unit(load_text(settings.source_path))
    arts = {u.article for u in units if u.article}
    missing = [n for n in range(1, 138) if str(n) not in arts]
    print(f"единиц:{len(units)}, статей:{len(arts)}, пропущены:{missing}")
    print("составные:", sorted(a for a in arts if "." in a))
    print("части ст.3:", Counter(u.article for u in units)["3"])
    return {"total": len(units), "data": units[:]}

@app.get("/get_chunks")
def get_chunks() -> dict:
    units = parse_unit(load_text(settings.source_path))
    chunks = chunker_units(units=units, min_chunk_chars=200, max_chunk_chars=900)
    return {"total": len(chunks), "chunks": chunks, "total_for": len({"True" for chunk in chunks if not chunk.id})}


@app.get("/search", response_model=SearchResponse)
def search(
        retriever: RetrieverDep,
        q: Annotated[str, Query(min_length=3, max_length=500)],
        k: Annotated[int, Query(ge=1, le=20)] = settings.default_k
    ) -> SearchResponse:
    start = perf_counter()
    results = retriever.search(query=q, k=k)
    citations = [Citation.model_validate(hit) for hit in results]
    took_ms = (perf_counter() - start) * 1000

    return SearchResponse(
        query=q,
        results=citations,
        took_ms=round(took_ms, 2),
        collection_version=retriever.store.collection.name
    )


@app.get("/readyz", response_model=dict)
def readyz(store: StoreDep) -> dict:
    count = store.count()
    if count <= 0:
        raise HTTPException(status_code=status.HTTP_503_SERVICE_UNAVAILABLE, detail="Коллекция пуста")

    return {"status": "ready", "collection": store.collection.name, "count": count}