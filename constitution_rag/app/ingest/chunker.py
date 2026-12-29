import re
from dataclasses import dataclass

from app.ingest.parser import Unit

SENTENCE_BOUNDARY = re.compile(r"(?<=[.!?;])\s+|\n+")
PART_NUMBER = re.compile(r"\d+\.")



@dataclass(frozen=True)
class Chunk:
    id: str                  # стабильный: "art-3-p-1", "art-65-p-1-2", "preamble"
    embed_text: str          # что индексируем (с заголовочным префиксом)
    quote: str               # чистый текст для выдачи пользователю
    ref: str                 # "Статья 3, часть 1"
    chapter: int | None
    chapter_title: str | None
    article: str | None
    part: int | None
    kind: str                # "article" | "preamble" | "transitional"


def merge_short_text(units: list[Unit], start: int, min_chunk_chars: int) -> tuple[int, str]:
    end = start
    quote = units[start].text.strip()

    while len(quote) < min_chunk_chars and end + 1 < len(units):
        current = units[end]
        following = units[end + 1]

        if (
            current.article is None
            or current.section != following.section
            or current.chapter != following.chapter
            or current.article != following.article
            or current.part is None
            or following.part != current.part + 1
        ):
            break

        quote = quote + "\n" + following.text.strip()
        end = end + 1

    return end, quote


def make_ref(first: Unit, last: Unit) -> tuple[str, str, str]:
    if first.article is not None:
        chunk_id = f"art-{first.article}"
        ref = f"Статья {first.article}"

        if first.part is None:
            return chunk_id, ref, "article"

        if first.part == last.part:
            return f"{chunk_id}-p-{first.part}", f"{ref}, часть {first.part}", "article"

        return f"{chunk_id}-p-{first.part}-{last.part}", f"{ref}, части {first.part}-{last.part}", "article"

    if first.section == "второй":
        ref = "Заключительные и переходные положения"

        if first.part is None:
            return "transitional", ref, "transitional"

        return f"transitional-p-{first.part}", f"{ref}, пункт {first.part}", "transitional"

    return "preamble", "Преамбула", "preamble"


def split_sentences(quote: str) -> list[str]:
    sentences: list[str] = []
    start = 0

    for boundary in SENTENCE_BOUNDARY.finditer(quote):
        before_boundary = quote[start:boundary.start()]
        last_line = before_boundary.rsplit("\n", 1)[-1].strip()

        if PART_NUMBER.fullmatch(last_line):
            continue

        sentences.append(quote[start:boundary.end()])
        start = boundary.end()

    if start < len(quote):
        sentences.append(quote[start:])

    return sentences


def split_long_quote(quote: str, max_chunk_chars: int) -> list[str]:
    if len(quote) <= max_chunk_chars:
        return [quote]
    sentences = split_sentences(quote)
    pieces: list[str] = []
    start = 0

    while start < len(sentences):
        end = start + 1
        piece = sentences[start]

        while end < len(sentences):
            candidate = piece + sentences[end]
            if len(candidate.strip()) > max_chunk_chars:
                break
            piece = candidate
            end = end + 1

        pieces.append(piece.strip())
        if end == len(sentences):
            break

        overlap_start = end - 1
        overlap_with_next = sentences[overlap_start] + sentences[end]

        if overlap_start > start and len(overlap_with_next.strip()) <= max_chunk_chars:
            start = overlap_start
        else:
            start = end

    return pieces


def make_embed_text(unit: Unit, ref: str, quote: str) -> str:
    fields: list[str] = []

    if unit.chapter is not None:
        fields.append(f"Глава {unit.chapter}")
    if unit.chapter_title:
        title = unit.chapter_title.rstrip(".")
        if title.isupper():
            title = title.capitalize()
        fields.append(title)

    fields.append(ref)
    return ". ".join(fields) + ". " + quote



def chunker_units(units: list[Unit], min_chunk_chars: int, max_chunk_chars: int) -> list[Chunk]:
    chunks: list[Chunk] = []
    index = 0

    while index < len(units):
        first = units[index]
        end, quote = merge_short_text(units=units, start=index, min_chunk_chars=min_chunk_chars)
        chunk_id, ref, kind = make_ref(first, units[end])
        pieces = split_long_quote(quote=quote, max_chunk_chars=max_chunk_chars)

        for piece_index, piece in enumerate(pieces, start=1):
            piece_id = chunk_id

            if len(pieces) > 1:
                piece_id = f"{chunk_id}-split-{piece_index}"

            chunks.append(Chunk(
                id=piece_id,
                embed_text=make_embed_text(unit=first, ref=ref, quote=piece),
                quote=piece,
                ref=ref,
                chapter=first.chapter,
                chapter_title=first.chapter_title,
                article=first.article,
                part=first.part,
                kind=kind,
            ))

        index = end + 1

    return chunks
