from openai import OpenAI
from pinecone import Pinecone

from config import Settings
from embeddings.embedder import embed_query
from vectorstore.pinecone_client import get_or_create_index, query_index

SYSTEM_PROMPT = (
    "You are a helpful assistant. Answer the user's question using ONLY the provided context. "
    "If the context does not contain enough information to answer, say so clearly. "
    "When referencing images or videos, mention the file name."
)


def build_context_block(matches: list[dict]) -> str:
    parts = []
    for i, match in enumerate(matches, 1):
        meta = match["metadata"]
        score = match["score"]
        modality = meta.get("modality", "unknown")
        file_name = meta.get("file_name", "unknown")

        if modality == "text":
            content = meta.get("content", "").strip()
            parts.append(f"[{i}] (text, score={score:.3f}, file={file_name})\n{content}")
        else:
            parts.append(f"[{i}] ({modality}, score={score:.3f}, file={file_name})")

    return "\n\n".join(parts)


def generate_answer(openai_client: OpenAI, model: str, query: str, context: str) -> str:
    response = openai_client.chat.completions.create(
        model=model,
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": f"Context:\n{context}\n\nQuestion: {query}"},
        ],
    )
    return response.choices[0].message.content


def run_query(query: str, settings: Settings) -> str:
    query_vector = embed_query(settings.google_api_key, query, settings.embedding_dimension)

    pc = Pinecone(api_key=settings.pinecone_api_key)
    index = get_or_create_index(pc, settings)
    matches = query_index(index, query_vector, settings.top_k)

    if not matches:
        return "No relevant content found in the knowledge base."

    context = build_context_block(matches)

    openai_client = OpenAI(
        base_url="https://openrouter.ai/api/v1",
        api_key=settings.openrouter_api_key,
    )
    return generate_answer(openai_client, settings.openrouter_model, query, context)
