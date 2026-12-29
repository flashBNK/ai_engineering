import sys
from unittest.mock import patch

import pytest

from scripts import ingest


@pytest.mark.parametrize("flags, expected", [([], False), (["--recreate"], True)])
def test_cli(monkeypatch, flags, expected):
    monkeypatch.setattr(sys, "argv", ["ingest", *flags])

    with patch.object(ingest, "ingest") as run:
        ingest.main()

    run.assert_called_once_with(recreate=expected)


def test_pipeline(capsys):
    with (
        patch.object(ingest, "Embedder") as model,
        patch.object(ingest, "VectorStore") as store,
    ):
        embed = model.return_value.embed_documents
        embed.side_effect = lambda texts: [[1, 0] for _ in texts]

        store.return_value.count.return_value = 123

        ingest.ingest(recreate=True)

    store.assert_called_once_with(recreate=True)

    data = store.return_value.upsert.call_args.kwargs
    chunks = data["chunks"]

    assert chunks

    embed.assert_called_once_with([c.embed_text for c in chunks])

    assert len(data["vectors"]) == len(chunks)

    output = capsys.readouterr().out

    assert f"Чанков: {len(chunks)}" in output
    assert "Записей в коллекции: 123" in output


def test_missing_vectors():
    with (
        patch.object(ingest, "Embedder") as model,
        patch.object(ingest, "VectorStore") as store,
    ):
        model.return_value.embed_documents.return_value = []

        with pytest.raises(ValueError):
            ingest.ingest(recreate=True)

        store.assert_not_called()
