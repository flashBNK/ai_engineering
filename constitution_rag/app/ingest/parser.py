from dataclasses import dataclass
import re

FOOTNOTE = re.compile(r"^<(?:\d+|\*)>")
FOOTNOTE_MARKER = re.compile(r"\s*<(?:\d+|\*)>")
SEPARATOR = re.compile(r"^-{3,}$")

@dataclass(frozen=True)
class Unit:
    section: str | None       # "первый" / "второй"
    chapter: int | None
    chapter_title: str | None
    article: str | None       # "3", "67.1"
    part: int | None          # номер части/пункта, None если нет нумерации
    text: str


def save_unit(
    units: list[Unit],
    buffer: list[str],
    section: str | None,
    chapter: str | None,
    chapter_title: str | None,
    article: str | None,
    part: str | None,
) -> None:
    unit_text = "\n".join(buffer).strip()

    if unit_text:
        units.append(
            Unit(
                section=section,
                chapter=chapter,
                chapter_title=chapter_title,
                article=article,
                part=part,
                text=unit_text,
            )
        )
    buffer.clear()


def parse_unit(text: str) -> list[Unit]:
    units: list[Unit] = []
    buffer: list[str] = []

    section = None
    chapter = None
    chapter_title = None
    article = None
    part = None

    for raw_line in text.splitlines():
        line = raw_line.strip()

        if FOOTNOTE.match(line) or SEPARATOR.fullmatch(line):
            continue
        
        line = FOOTNOTE_MARKER.sub("", line)
        lower_line = line.casefold()

        if lower_line in ("раздел первый", "раздел второй"):
            save_unit(units, buffer, section, chapter, chapter_title, article, part)
            section = lower_line.removeprefix("раздел ")
            chapter = None
            chapter_title = None
            article = None
            part = None
            continue

        if lower_line.startswith("глава "):
            number, dot, title = line[len("глава "):].partition(".")
            if dot and number.isdecimal():
                save_unit(units, buffer, section, chapter, chapter_title, article, part)
                chapter = int(number)
                chapter_title = title.strip() or None
                article = None
                part = None
                continue

        if chapter is not None and chapter_title is None:
            if line:
                chapter_title = line.strip()
            continue

        if section == "второй" and lower_line == "заключительные и переходные положения":
            continue

        if section == "первый" and line.startswith("Статья "):
            number = line.removeprefix("Статья ")
            if all(piece.isdecimal() for piece in number.split(".")):
                save_unit(units, buffer, section, chapter, chapter_title, article, part)
                article = number
                part = None
                continue

        if article is not None or section == "второй":
            number, dot, _ = line.partition(". ")
            if dot and number.isdecimal():
                save_unit(units, buffer, section, chapter, chapter_title, article, part)
                part = int(number)

        buffer.append(line)

    save_unit(units, buffer, section, chapter, chapter_title, article, part)
    return units

