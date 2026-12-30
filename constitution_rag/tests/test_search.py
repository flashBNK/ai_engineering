from unittest.mock import Mock, patch

import pytest
from fastapi.testclient import TestClient

from app.deps import get_embedder, get_store
from app.main import app
from app.search.store import Hit


@pytest.fixture
def api():
    embedder, store = Mock(), Mock()

    store.collection.name = "test_v1"
    store.search.return_value = []

    overrides = {get_embedder: lambda: embedder, get_store: lambda: store}

    with patch.dict(app.dependency_overrides, overrides):
        yield TestClient(app), embedder, store


def test_search(api):
    client, embedder, store = api
    store.search.return_value = [Hit("3-1", "Текст", "Статья 3", "3", 1, 0.91)]
    query = "кто является источником власти"
    response = client.get("/search", params={"q": query, "k": 3})

    assert response.status_code == 200

    data = response.json()

    assert data["query"] == query
    assert data["collection_version"] == "test_v1"
    assert data["took_ms"] >= 0
    assert data["results"] == [
        {
            "quote": "Текст",
            "ref": "Статья 3",
            "article": "3",
            "part": 1,
            "score": 0.91,
        }
    ]

    store.search.assert_called_once_with(vector=embedder.embed_query.return_value, k=3)


def test_expand_query(api):
    client, embedder, store = api
    query = "сколько длится срок полномочий президента"
    response = client.get("/search", params={"q": query})

    assert response.status_code == 200
    assert response.json()["query"] == query

    embedder.embed_query.assert_called_once_with(f"{query} (сколько лет)")

    assert store.search.call_args.kwargs["k"] == 5


@pytest.mark.parametrize(
    "length, k, status",
    [
        (2, 5, 422),
        (501, 5, 422),
        (3, 0, 422),
        (3, 21, 422),
        (3, 1, 200),
        (500, 20, 200),
    ],
)
def test_validation(api, length, k, status):
    client, _, _ = api
    response = client.get("/search", params={"q": "а" * length, "k": k})

    assert response.status_code == status


@pytest.mark.parametrize("count, status", [(0, 503), (1, 200)])
def test_readyz(api, count, status):
    client, _, store = api
    store.count.return_value = count
    response = client.get("/readyz")

    assert response.status_code == status