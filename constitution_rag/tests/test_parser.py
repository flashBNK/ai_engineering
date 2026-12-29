from pathlib import Path

from app.ingest.loader import load_text
from app.ingest.parser import parse_unit


def test_parser():
    text = load_text(Path("data/raw/constitution.txt"))
    units = parse_unit(text)
    articles = {unit.article for unit in units}

    assert "1" in articles, "Нет статьи 1"
    assert "67.1" in articles, "Нет статьи 67.1"
    assert "137" in articles, "Нет статьи 137"

    for num in range(1, 138):
        assert str(num) in articles, f"Статья {num} пропущена"

    for index, unit in enumerate(units):
        if unit.article is not None:
            assert unit.chapter is not None, f"У статьи {unit.article} нет главы"

        assert unit.text.strip(), f"Юнит {index} не имеет текста"

    parts = [unit.part for unit in units if unit.article == "3"]
    assert parts == [1, 2, 3, 4], f"Части статьи {parts}, вместо [1, 2, 3, 4]"
