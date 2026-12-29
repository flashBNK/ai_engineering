from collections import Counter

from fastapi import FastAPI
from app.config import settings
from app.ingest.chunker import chunker_units
from app.ingest.loader import load_text
from app.ingest.parser import parse_unit

app = FastAPI(title="Constitution RAG", version="0.1.0")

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