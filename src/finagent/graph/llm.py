from functools import lru_cache
from langchain.chat_models import init_chat_model

from langchain_core.language_models import BaseChatModel

from finagent.config import get_settings


@lru_cache
def get_llm(tier: str = "strong") -> BaseChatModel:
    """Return a chat model by tier: 'strong' or 'cheap'."""
    settings = get_settings()
    model = settings.MODEL_STRONG if tier == "strong" else settings.MODEL_CHEAP

    kwargs: dict = {}
    if model.startswith("google_genai:"):
        kwargs["api_key"] = settings.google_api_key
    elif model.startswith("ollama:"):
        kwargs["num_ctx"] = 8192   # Ollama default size of the context（ 2048~4096 token）
    return init_chat_model(model, temperature=0, **kwargs)