from functools import lru_cache

from sentence_transformers import SentenceTransformer

from app.config import settings


class Embedder:
    def __init__(
            self,
            model_name: str = settings.embedding_model,
            device: str = settings.embedding_device,
            batch_size: int = 32
        ):
        self.model = SentenceTransformer(model_name, device=device)
        self.batch_size = batch_size
        self.is_e5 = model_name.lower().split("/")[-1].startswith(("e5-", "multilingual-e5-"))

    @property
    def dim(self) -> int:
        dim = self.model.get_embedding_dimension()
        if dim is None:
            raise ValueError("Не удалось определить размерность эмбеддинга")
        return dim


    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        if not texts:
            return []

        if self.is_e5:
            texts = [f"passage: {text}" for text in texts]

        embeddings = self.model.encode(
            texts,
            batch_size=self.batch_size,
            normalize_embeddings=True,
            show_progress_bar=False,
            convert_to_numpy=True
        )

        return embeddings.tolist()


    def embed_query(self, text: str) -> list[float]:
        return list(self.embed_query_cached(text))


    @lru_cache(maxsize=1024)
    def embed_query_cached(self, text: str) -> tuple[float, ...]:
        if self.is_e5:
            text = f"query: {text}"

        embedding = self.model.encode(
            text,
            normalize_embeddings=True,
            convert_to_numpy=True,
            show_progress_bar=False,
        )

        return tuple(embedding.tolist())