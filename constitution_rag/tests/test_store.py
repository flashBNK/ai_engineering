from dataclasses import replace
from unittest.mock import patch

import pytest

from app.ingest.chunker import Chunk
from app.search.store import VectorStore


@pytest.fixture
def store(tmp_path):
    return VectorStore(tmp_path, "test_store")


@pytest.fixture
def chunk():
    return Chunk(
        id="art-3-p-1",
        embed_text="Статья 3. Текст",
        quote="Текст",
        ref="Статья 3, часть 1",
        chapter=1,
        chapter_title=None,
        article="3",
        part=1,
        kind="article",
    )


def test_upsert(store, chunk):
    assert store.count() == 0

    store.upsert([chunk], [[1, 0]])
    store.upsert([replace(chunk, quote="Обновлено")], [[0, 1]])

    assert store.count() == 1
    assert store.get_by_article("3")[0].quote == "Обновлено"
    assert "chapter_title" not in store.collection.get()["metadatas"][0]


def test_wrong_length(store, chunk):
    with pytest.raises(ValueError):
        store.upsert([chunk], [])


def test_batches(store, chunk):
    chunks = [replace(chunk, id=str(i)) for i in range(513)]

    with patch.object(store.collection, "upsert") as write:
        store.upsert(chunks, [[1, 0]] * 513)

    assert [len(c.kwargs["ids"]) for c in write.call_args_list] == [512, 1]


def test_search(store, chunk):
    other = replace(chunk, id="art-4", article="4")

    store.upsert([chunk, other], [[3, 4], [0, 1]])

    hits = store.search([1, 0], k=2)

    assert [h.id for h in hits] == [chunk.id, other.id]
    assert [h.score for h in hits] == pytest.approx([0.6, 0], abs=1e-6)

    filtered = store.search([1, 0], k=1, where={"article": "4"})

    assert filtered[0].id == other.id
    assert store.search([1, 0], k=0) == []


def test_article(store, chunk):
    second = replace(chunk, id="art-3-p-2", part=2)

    store.upsert([second, chunk], [[0, 1], [1, 0]])

    hits = store.get_by_article("3")

    assert [h.part for h in hits] == [1, 2]
    assert all(h.score is None for h in hits)
    assert store.get_by_article("999") == []


def test_recreate(store, chunk, tmp_path):
    store.upsert([chunk], [[1, 0]])

    assert VectorStore(tmp_path, "test_store").count() == 1
    assert VectorStore(tmp_path, "test_store", recreate=True).count() == 0