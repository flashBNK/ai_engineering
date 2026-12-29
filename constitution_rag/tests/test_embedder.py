import numpy as np
import pytest

from app.search.embedder import Embedder


@pytest.fixture(scope="module")
def embedder() -> Embedder:
    return Embedder()


def test_embedding_dimension(embedder):
    assert embedder.dim == 384


def test_embed_query(embedder):
    vector = embedder.embed_query("кто источник власти")

    assert isinstance(vector, list)
    assert len(vector) == embedder.dim
    assert all(isinstance(value, float) for value in vector)
    assert np.isclose(np.linalg.norm(vector), 1.0)


def test_embed_documents(embedder):
    texts = [
        "Народ является источником власти",
        "Правосудие осуществляется только судом",
        "Россия является федеративным государством",
    ]

    vectors = embedder.embed_documents(texts)

    assert isinstance(vectors, list)
    assert len(vectors) == len(texts)

    for vector in vectors:
        assert isinstance(vector, list)
        assert len(vector) == embedder.dim
        assert np.isclose(np.linalg.norm(vector), 1.0)


def test_empty_documents(embedder):
    assert embedder.embed_documents([]) == []


def test_query_cache(embedder):
    embedder.embed_query_cached.cache_clear()

    query = "кто источник власти"

    first_vector = embedder.embed_query(query)
    second_vector = embedder.embed_query(query)

    cache_info = embedder.embed_query_cached.cache_info()

    assert first_vector == second_vector
    assert cache_info.misses == 1
    assert cache_info.hits == 1


def test_semantic_similarity(embedder):
    query = "кто источник власти"

    documents = [
        (
            "Носителем суверенитета и единственным источником "
            "власти в РФ является её многонациональный народ"
        ),
        (
            "Судебная система Российской Федерации устанавливается "
            "Конституцией Российской Федерации и федеральным "
            "конституционным законом."
        ),
    ]

    query_vector = embedder.embed_query(query)
    document_vectors = embedder.embed_documents(documents)

    relevant_score = np.dot(
        query_vector,
        document_vectors[0],
    )

    irrelevant_score = np.dot(
        query_vector,
        document_vectors[1],
    )

    assert relevant_score > irrelevant_score
    assert relevant_score - irrelevant_score > 0.03