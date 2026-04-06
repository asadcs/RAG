from flask import Flask, request, jsonify, render_template_string
import os
import anthropic
from pinecone import Pinecone

from config import Settings
from embeddings.embedder import embed_query
from vectorstore.pinecone_client import get_or_create_index, query_index
from retrieval.rag_pipeline import build_context_block

app = Flask(__name__)
settings = Settings()

SYSTEM_PROMPT = (
    "You are a helpful assistant. Answer the user's question using ONLY the provided context. "
    "If the context doesn't contain enough information, say so clearly. "
    "When referencing images or videos, mention the file name."
)

HTML = """<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8"/>
  <meta name="viewport" content="width=device-width, initial-scale=1.0"/>
  <title>RAG Chat</title>
  <style>
    *, *::before, *::after { box-sizing: border-box; margin: 0; padding: 0; }

    body {
      font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif;
      background: #0d0d0d;
      color: #e8e8e8;
      height: 100dvh;
      display: flex;
      flex-direction: column;
    }

    header {
      padding: 14px 20px;
      background: #111;
      border-bottom: 1px solid #222;
      display: flex;
      align-items: center;
      gap: 10px;
      flex-shrink: 0;
    }

    header .dot {
      width: 8px; height: 8px;
      border-radius: 50%;
      background: #6366f1;
    }

    header h1 { font-size: 0.95rem; font-weight: 600; color: #e8e8e8; }
    header span { font-size: 0.8rem; color: #555; margin-left: auto; }

    #chat {
      flex: 1;
      overflow-y: auto;
      padding: 24px 20px;
      display: flex;
      flex-direction: column;
      gap: 18px;
      scroll-behavior: smooth;
    }

    #chat::-webkit-scrollbar { width: 4px; }
    #chat::-webkit-scrollbar-track { background: transparent; }
    #chat::-webkit-scrollbar-thumb { background: #333; border-radius: 4px; }

    .bubble {
      max-width: 75%;
      padding: 11px 15px;
      border-radius: 14px;
      line-height: 1.55;
      font-size: 0.92rem;
      white-space: pre-wrap;
      word-break: break-word;
    }

    .user {
      align-self: flex-end;
      background: #6366f1;
      color: #fff;
      border-bottom-right-radius: 4px;
    }

    .assistant {
      align-self: flex-start;
      background: #1a1a1a;
      color: #e0e0e0;
      border: 1px solid #272727;
      border-bottom-left-radius: 4px;
    }

    .sources {
      font-size: 0.73rem;
      color: #555;
      margin-top: 7px;
      padding-top: 7px;
      border-top: 1px solid #2a2a2a;
    }

    .thinking {
      color: #555;
      font-style: italic;
      animation: pulse 1.4s ease-in-out infinite;
    }

    @keyframes pulse {
      0%, 100% { opacity: 0.5; }
      50% { opacity: 1; }
    }

    #footer {
      padding: 14px 20px;
      background: #111;
      border-top: 1px solid #222;
      display: flex;
      gap: 10px;
      flex-shrink: 0;
    }

    #input {
      flex: 1;
      padding: 10px 14px;
      background: #1a1a1a;
      border: 1px solid #2a2a2a;
      border-radius: 10px;
      color: #e8e8e8;
      font-size: 0.92rem;
      outline: none;
      resize: none;
      height: 42px;
      max-height: 120px;
      overflow-y: auto;
      line-height: 1.4;
      transition: border-color 0.15s;
    }

    #input:focus { border-color: #6366f1; }
    #input::placeholder { color: #444; }

    #send {
      padding: 0 18px;
      height: 42px;
      background: #6366f1;
      color: #fff;
      border: none;
      border-radius: 10px;
      font-size: 0.9rem;
      font-weight: 600;
      cursor: pointer;
      transition: background 0.15s, opacity 0.15s;
      flex-shrink: 0;
    }

    #send:hover { background: #5254cc; }
    #send:disabled { opacity: 0.4; cursor: not-allowed; }
  </style>
</head>
<body>
  <header>
    <div class="dot"></div>
    <h1>RAG Chat</h1>
    <span>claude-sonnet-4-6</span>
  </header>

  <div id="chat"></div>

  <div id="footer">
    <textarea id="input" placeholder="Ask something about your documents…" rows="1"></textarea>
    <button id="send" onclick="send()">Send</button>
  </div>

  <script>
    const chat = document.getElementById('chat');
    const input = document.getElementById('input');
    const btn = document.getElementById('send');

    input.addEventListener('keydown', e => {
      if (e.key === 'Enter' && !e.shiftKey) { e.preventDefault(); send(); }
    });

    input.addEventListener('input', () => {
      input.style.height = '42px';
      input.style.height = Math.min(input.scrollHeight, 120) + 'px';
    });

    function addBubble(role, text, sources) {
      const el = document.createElement('div');
      el.className = 'bubble ' + role;
      el.textContent = text;
      if (sources && sources.length) {
        const s = document.createElement('div');
        s.className = 'sources';
        s.textContent = '📎 ' + sources.join('  ·  ');
        el.appendChild(s);
      }
      chat.appendChild(el);
      chat.scrollTop = chat.scrollHeight;
      return el;
    }

    async function send() {
      const text = input.value.trim();
      if (!text) return;
      input.value = '';
      input.style.height = '42px';
      btn.disabled = true;

      addBubble('user', text);
      const thinking = addBubble('assistant thinking', 'Thinking…');

      try {
        const res = await fetch('/chat', {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({ message: text }),
        });
        const data = await res.json();
        chat.removeChild(thinking);
        addBubble('assistant', data.answer, data.sources);
      } catch (err) {
        thinking.textContent = 'Something went wrong. Try again.';
        thinking.classList.remove('thinking');
      }

      btn.disabled = false;
      input.focus();
    }
  </script>
</body>
</html>
"""


@app.route("/")
def index():
    return render_template_string(HTML)


@app.route("/chat", methods=["POST"])
def chat():
    data = request.get_json()
    message = (data or {}).get("message", "").strip()
    if not message:
        return jsonify({"error": "Empty message"}), 400

    try:
        # Retrieve context from Pinecone
        query_vector = embed_query(settings.google_api_key, message, settings.embedding_dimension)

        pc = Pinecone(api_key=settings.pinecone_api_key)
        index = get_or_create_index(pc, settings)
        matches = query_index(index, query_vector, settings.top_k)

        sources = list({m["metadata"].get("file_name", "") for m in matches if m["metadata"].get("file_name")})
        context = build_context_block(matches) if matches else "No relevant context found."

        # Generate answer with claude-sonnet-4-6 via Anthropic SDK
        anthropic_key = os.getenv("ANTHROPIC_API_KEY", "")
        if not anthropic_key:
            return jsonify({"answer": "ANTHROPIC_API_KEY is not set in .env", "sources": []}), 500

        client = anthropic.Anthropic(api_key=anthropic_key)
        response = client.messages.create(
            model="claude-sonnet-4-6",
            max_tokens=4096,
            system=SYSTEM_PROMPT,
            messages=[
                {"role": "user", "content": f"Context:\n{context}\n\nQuestion: {message}"}
            ],
        )

        answer = next((b.text for b in response.content if b.type == "text"), "")
        return jsonify({"answer": answer, "sources": sources})

    except Exception as e:
        return jsonify({"answer": f"Error: {str(e)}", "sources": []}), 500


if __name__ == "__main__":
    settings.validate()
    print("RAG Chat running at http://localhost:5000")
    app.run(debug=True, port=5000)
