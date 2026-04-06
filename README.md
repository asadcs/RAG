# Multimodal RAG Chat

A fully local, production-ready Retrieval-Augmented Generation (RAG) system that ingests documents, images, and videos into a Pinecone vector database using Google's Gemini Embedding 2 model, then serves answers through a sleek chat interface powered by a free LLM via OpenRouter.

---

## Screenshot

### Document Chat Assistant
![RAG Chat UI](Screenshot%202026-04-06%20230714.png)

---

## Overview

Multimodal RAG Chat is a Python-based pipeline that lets you chat with your own files. Drop in PDFs, images, or videos — the system embeds them into a unified vector space using Gemini's multimodal embedding model, stores them in Pinecone, and answers your questions with context retrieved at query time. No cloud infrastructure required beyond API keys.

---

## Architecture

```mermaid
flowchart TD
    A[Input Files] --> B[Ingestion Layer]
    B --> C[Gemini Embedding 2 Preview]
    C --> D[Pinecone Vector DB]
    E[User Query] --> F[Query Embedder]
    F --> D
    D --> G[Top-K Retrieval]
    G --> H[Context Builder]
    H --> I[LLM via OpenRouter]
    I --> J[Chat UI - Flask]

    A -->|.txt .md .pdf| B
    A -->|.png .jpg .webp| B
    A -->|.mp4 .mov| B
```

---

## Features

- **Multimodal ingestion** — text, images, and video in a single unified vector space
- **Gemini Embedding 2 Preview** — Google's latest multimodal embedding model (1536 dimensions)
- **Pinecone vector store** — serverless cosine similarity search
- **Free LLM** — answers generated via OpenRouter (no paid API required)
- **Beautiful chat UI** — two-panel dark interface with avatars, source chips, and animated thinking dots
- **CLI tools** — `ingest` and `query` commands for scripting and automation
- **Zero ffmpeg dependency** — video bytes sent directly to Gemini API for frame sampling

---

## Tech Stack

| Layer | Technology |
|---|---|
| Embeddings | Google Gemini Embedding 2 Preview |
| Vector DB | Pinecone (Serverless) |
| LLM | OpenRouter (free tier) |
| Backend | Python + Flask |
| PDF Parsing | pypdf |
| CLI | Click + tqdm |

---

## Project Structure

```
RAG/
├── .env                        # API keys (git-ignored)
├── .gitignore
├── requirements.txt
├── main.py                     # CLI: ingest & query commands
├── app.py                      # Flask chat web app
├── config.py                   # Settings dataclass
├── data/                       # Drop your files here
├── ingestion/
│   ├── loader.py               # File discovery & classification
│   ├── text_processor.py       # PDF/text chunking (800 chars / 150 overlap)
│   ├── image_processor.py      # Image byte reader
│   └── video_processor.py      # Video byte reader (skips >150 MB)
├── embeddings/
│   └── embedder.py             # Gemini embed_content wrapper
├── vectorstore/
│   └── pinecone_client.py      # Index creation, batched upsert, query
└── retrieval/
    └── rag_pipeline.py         # Query → retrieve → LLM → answer
```

---

## Getting Started

### 1. Clone and install dependencies

```bash
git clone <your-repo-url>
cd RAG
pip install -r requirements.txt
```

### 2. Configure environment variables

Fill in your API keys in `.env`:

```env
GOOGLE_API_KEY=your_gemini_api_key_here
PINECONE_API_KEY=your_pinecone_api_key_here
PINECONE_INDEX_NAME=multimodal-rag
PINECONE_CLOUD=aws
PINECONE_REGION=us-east-1
OPENROUTER_API_KEY=your_openrouter_api_key_here
OPENROUTER_MODEL=openai/gpt-oss-20b:free
EMBEDDING_DIMENSION=1536
TOP_K=5
```

### 3. Add your files

```
data/
├── report.pdf
├── product-photo.png
└── demo-clip.mp4
```

### 4. Ingest files into Pinecone

```bash
python main.py ingest ./data
```

### 5. Query from the CLI

```bash
python main.py query "What is this document about?"
```

### 6. Launch the chat UI

```bash
python app.py
```

Open **http://localhost:5000** in your browser.

---

## Data Flow

```mermaid
sequenceDiagram
    participant User
    participant CLI
    participant Gemini
    participant Pinecone
    participant OpenRouter

    User->>CLI: ingest ./data
    CLI->>Gemini: embed_content (RETRIEVAL_DOCUMENT)
    Gemini-->>CLI: float[1536] vectors
    CLI->>Pinecone: upsert vectors + metadata

    User->>CLI: query "What is X?"
    CLI->>Gemini: embed_content (RETRIEVAL_QUERY)
    Gemini-->>CLI: float[1536] query vector
    CLI->>Pinecone: top-k cosine search
    Pinecone-->>CLI: matched chunks + metadata
    CLI->>OpenRouter: prompt with retrieved context
    OpenRouter-->>CLI: grounded answer
```

---

## Supported File Types

| Type | Extensions |
|---|---|
| Text | `.txt`, `.md`, `.pdf` |
| Images | `.png`, `.jpg`, `.jpeg`, `.webp` |
| Video | `.mp4`, `.mov` (max ~150 MB / 120s) |

---

## Key Design Decisions

| Decision | Choice | Reason |
|---|---|---|
| Embedding model | `gemini-embedding-2-preview` | Only model with unified multimodal space |
| Dimension | 1536 | Google's recommended balanced size |
| Task types | `RETRIEVAL_DOCUMENT` / `RETRIEVAL_QUERY` | Asymmetric pair for best retrieval quality |
| Video handling | Raw bytes to API | Model samples 32 frames internally — no ffmpeg |
| Text chunking | 800 chars / 150 overlap | Simple, no extra deps, fits token limits |
| Pinecone batch | 100 vectors | Safe under the 1000-vector upsert limit |

---

## Roadmap

- [ ] Multi-file drag-and-drop ingestion from the UI
- [ ] Conversation history / multi-turn memory
- [ ] Streaming responses
- [ ] Namespace support for multiple document collections
- [ ] Docker deployment

---

## License

MIT
