
from functools import lru_cache
from sentence_transformers import SentenceTransformer
from finagent.config import get_settings


# BGE models recommend prefixing *queries* (not documents) with an
# instruction to improve retrieval quality.
_QUERY_PREFIX = "Represent this sentence for searching relevant passages: "


@lru_cache
def _get_model() -> SentenceTransformer:
    """Load the model once and cache it (loading takes seconds)."""
    return SentenceTransformer(get_settings().embedding_model)



def embed_texts(texts: list[str], input_type: str) -> list[list[float]]:
    """Embed texts. input_type: 'document' or 'query'."""
    if input_type == "query":
        texts = [_QUERY_PREFIX + t for t in texts]

    model = _get_model()
    vectors = model.encode(texts, batch_size=32, normalize_embeddings=True,
                           show_progress_bar=len(texts) > 10)
    return vectors.tolist()
