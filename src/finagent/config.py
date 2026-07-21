from functools import lru_cache

from pydantic_settings import BaseSettings, SettingsConfigDict
from dotenv import load_dotenv
from pathlib import Path



# Anchor the .env file to the project root, independent of CWD.
# __file__ = .../src/finagent/config.py -> parents[2] = project root
_PROJECT_ROOT = Path(__file__).resolve().parents[2]

load_dotenv(_PROJECT_ROOT / ".env")

class Settings(BaseSettings):



    MODEL_STRONG: str = "google_genai:gemma-4-31b-it"
    # MODEL_STRONG: str = "google_genai:gemini-3.1-flash-lite"
    # MODEL_CHEAP: str = "google_genai:gemini-3.1-flash-lite"
    MODEL_CHEAP: str = "google_genai:gemma-4-31b-it"
    # MODEL_STRONG: str = "ollama:llama3.1"
    # MODEL_CHEAP: str = "ollama:llama3.1"
    max_calc_attempts: int = 3
    embedding_model: str = "BAAI/bge-large-en-v1.5"
    google_api_key: str = ""
    max_retrieval_attempts: int = 2
    model_config = SettingsConfigDict(env_file=_PROJECT_ROOT / ".env",
                                      extra="ignore")
    database_url : str = "postgresql://finagent:finagent@localhost:5432/finagent"

@lru_cache
def get_settings() -> Settings:
    return Settings()