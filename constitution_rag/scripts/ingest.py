import argparse
from time import perf_counter

from app.config import settings
from app.ingest.loader import load_text
from app.ingest.parser import parse_unit
from app.ingest.chunker import chunker_units
from app.search.embedder import Embedder
from app.search.store import VectorStore


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Индексация Конституции РФ в ChromaDB")
    parser.add_argument(
        "--recreate",
        action="store_true",
        help="Удалить существующую коллекцию и создать заново"
    )

    return parser.parse_args()


def ingest(recreate: bool = False) -> None:
    start_time = perf_counter()

    print("Начало работы")
    print(f"Источник: {settings.source_path}")
    print(f"Коллекция: {settings.collection_name}")
    print(f"Модель: {settings.embedding_model}")

    print("Загрузка документа")

    text = load_text(settings.source_path)

    print(f"Количество символов: {len(text)}")

    print("Парсинг")

    units = parse_unit(text)

    print(f"Количество юнитов: {len(units)}")

    print("Чанкинг")

    chunks = chunker_units(units, min_chunk_chars=settings.min_chunk_chars, max_chunk_chars=settings.max_chunk_chars)

    print(f"Количество чанков: {len(chunks)}")

    print("Вычисление эмбеддингов")

    embedder = Embedder()
    texts = [chunk.embed_text for chunk in chunks]
    vectors = embedder.embed_documents(texts)

    print(f"Количество векторов: {len(vectors)}")
    print(f"Размерность вектора: {embedder.dim}")

    print("Сохранение в ChromaDB")

    if len(vectors) != len(chunks):
        raise ValueError("Количество векторов и чанков не совпадает")

    if recreate:
        print("Пересоздание коллекции")

    store = VectorStore(recreate=recreate)
    store.upsert(vectors=vectors, chunks=chunks)
    stored_count = store.count()

    elapsed_time = perf_counter() - start_time

    print("\nИндексация завершена")
    print("-" * 40)
    print(f"Структурных единиц: {len(units)}")
    print(f"Чанков: {len(chunks)}")
    print(f"Эмбеддингов: {len(vectors)}")
    print(f"Записей в коллекции: {stored_count}")
    print(f"Время выполнения: {elapsed_time:.2f} сек.")


def main() -> None:
    args = parse_args()
    ingest(recreate=args.recreate)

if __name__ == "__main__":
    main()