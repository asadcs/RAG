from google import genai
from google.genai import types
from tenacity import retry, wait_exponential, stop_after_attempt, retry_if_exception_type

MULTIMODAL_MODEL = "gemini-embedding-2-preview"

_client = None


def _get_client(api_key: str):
    global _client
    if _client is None:
        _client = genai.Client(api_key=api_key)
    return _client


def _make_retry(func):
    return retry(
        wait=wait_exponential(multiplier=1, min=2, max=60),
        stop=stop_after_attempt(6),
    )(func)


def embed_record(api_key: str, record: dict, output_dimensionality: int = 1536, task_type: str = "RETRIEVAL_DOCUMENT") -> list[float]:
    """Embed any ingestion record using Gemini Embedding 2 Preview."""
    client = _get_client(api_key)

    @_make_retry
    def _call_text():
        result = client.models.embed_content(
            model=MULTIMODAL_MODEL,
            contents=record["content"],
            config=types.EmbedContentConfig(
                task_type=task_type,
                output_dimensionality=output_dimensionality,
            ),
        )
        return result.embeddings[0].values

    @_make_retry
    def _call_multimodal():
        part = types.Part.from_bytes(data=record["bytes"], mime_type=record["mime_type"])
        result = client.models.embed_content(
            model=MULTIMODAL_MODEL,
            contents=types.Content(parts=[part]),
            config=types.EmbedContentConfig(
                task_type=task_type,
                output_dimensionality=output_dimensionality,
            ),
        )
        return result.embeddings[0].values

    if record["modality"] == "text":
        return _call_text()
    else:
        return _call_multimodal()


def embed_query(api_key: str, query_text: str, output_dimensionality: int = 1536) -> list[float]:
    """Embed a query string using RETRIEVAL_QUERY task type."""
    client = _get_client(api_key)

    @_make_retry
    def _call():
        result = client.models.embed_content(
            model=MULTIMODAL_MODEL,
            contents=query_text,
            config=types.EmbedContentConfig(
                task_type="RETRIEVAL_QUERY",
                output_dimensionality=output_dimensionality,
            ),
        )
        return result.embeddings[0].values

    return _call()
