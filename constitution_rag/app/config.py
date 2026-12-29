from pathlib import Path
from pydantic_settings import BaseSettings, SettingsConfigDict

BASE_DIR = Path(__file__).resolve().parent.parent

class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file= BASE_DIR / ".env", env_prefix="APP_", extra="ignore")

    # data
    source_path: Path = BASE_DIR / "data" / "raw" / "constitution.txt"
    revision: str = "1993-12-12 (ред. 2020)"

    # векторное хранилище
    chroma_path: Path = BASE_DIR / "data" / "chroma"
    collection_name: str = "constitution_e5_small_v1"

    # эмбеддинги
    embedding_model: str = "intfloat/multilingual-e5-small"
    embedding_device: str = "cpu"

    # чанкование
    min_chunk_chars: int = 200
    max_chunk_chars: int = 900

    # поиск
    default_k: int = 5
    candidate_k: int = 30
    min_score: float = 0.8
    use_hybrid: bool = True

    # LLM
    llm_enabled: bool = False
    llm_base_url: str | None = "http://localhost:11434/v1"
    llm_api_key: str = "not needed"
    llm_model: str = "qwen2.5:7b-instruct"
    llm_timeout: float = 30.0
    llm_max_tokens: int = 500


settings = Settings()