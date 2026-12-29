from collections import Counter
from pathlib import Path

from app.ingest.chunker import chunker_units
from app.ingest.loader import load_text
from app.ingest.parser import parse_unit


def test_chunker_units():
    text = load_text(Path("data/raw/constitution.txt"))
    min_chars, max_chars = 200, 900

    units = parse_unit(text)
    chunks = chunker_units(units, min_chars, max_chars)

    assert chunks
    assert chunks == chunker_units(
        parse_unit(text), min_chars, max_chars
    )

    counts = Counter(chunk.id for chunk in chunks)
    duplicates = {
        chunk_id
        for chunk_id, count in counts.items()
        if count > 1
    }

    for chunk in chunks:
        if chunk.id in duplicates:
            print("\nДУБЛИКАТ:")
            print("ID:", chunk.id)
            print("Ref:", chunk.ref)
            print("Quote:", chunk.quote)

    for chunk in chunks:
        size = len(chunk.quote)

        if not min_chars <= size <= max_chars:
            print("Нестандартный размер:", chunk.id, size)

    print("Всего чанков:", len(chunks))
    print("Уникальных ID:", len(counts))

    assert not duplicates, f"Повторяющиеся ID: {duplicates}"

    preambles = [
        unit for unit in units
        if unit.section is None and unit.article is None
    ]

    assert len(preambles) == 1, "Должна быть одна преамбула"

    for unit in units:
        if unit.section == "первый":
            assert unit.article is not None, (
                f"Найден текст вне статьи: {unit.text[:100]}"
            )