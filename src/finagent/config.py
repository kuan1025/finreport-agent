from functools import lru_cache

from pydantic_settings import BaseSettings, SettingsConfigDict



class Settings(BaseSettings):

    # MODEL_STRONG: str = "google_genai:gemini-3.5-flash"
    MODEL_STRONG: str = "google_genai:gemini-3.1-flash-lite"
    MODEL_CHEAP: str = "google_genai:gemini-3.1-flash-lite"
    # MODEL_STRONG: str = "ollama:llama3.1"
    # MODEL_CHEAP: str = "ollama:llama3.1"
    max_calc_attempts: int = 3
    embedding_model: str = "BAAI/bge-large-en-v1.5"
    google_api_key: str = ""
    max_retrieval_attempts: int = 2
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")
    database_url : str = "postgresql://finagent:finagent@localhost:5432/finagent"

@lru_cache
def get_settings() -> Settings:
    return Settings()