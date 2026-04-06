from flask import Flask, request, jsonify, render_template_string
import os
import traceback
from openai import OpenAI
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
      overflow: hidden;
    }

    /* ── Sidebar ── */
    #sidebar {
      width: 220px;
      flex-shrink: 0;
      background: #0a0a0a;
      border-right: 1px solid #1e1e1e;
      display: flex;
      flex-direction: column;
      padding: 0;
    }

    #sidebar .logo {
      display: flex;
      align-items: center;
      gap: 10px;
      padding: 20px 16px 18px;
      border-bottom: 1px solid #1a1a1a;
    }

    #sidebar .logo .icon {
      width: 32px; height: 32px;
      background: linear-gradient(135deg, #6366f1, #8b5cf6);
      border-radius: 8px;
      display: flex; align-items: center; justify-content: center;
      font-size: 16px;
      flex-shrink: 0;
    }

    #sidebar .logo span {
      font-size: 0.9rem;
      font-weight: 700;
      color: #e8e8e8;
      letter-spacing: -0.01em;
    }

    #sidebar nav {
      padding: 12px 8px;
      flex: 1;
    }

    #sidebar nav a {
      display: flex;
      align-items: center;
      gap: 10px;
      padding: 8px 10px;
      border-radius: 8px;
      font-size: 0.85rem;
      color: #888;
      text-decoration: none;
      cursor: pointer;
      transition: background 0.15s, color 0.15s;
      margin-bottom: 2px;
    }

    #sidebar nav a.active {
      background: #1a1a2e;
      color: #a5b4fc;
    }

    #sidebar nav a:hover:not(.active) {
      background: #141414;
      color: #ccc;
    }

    #sidebar nav a .nav-icon { font-size: 14px; }

    #sidebar .sidebar-footer {
      padding: 16px;
      border-top: 1px solid #1a1a1a;
    }

    #sidebar .model-badge {
      background: #111;
      border: 1px solid #222;
      border-radius: 8px;
      padding: 10px 12px;
    }

    #sidebar .model-badge .model-label {
      font-size: 0.68rem;
      color: #555;
      text-transform: uppercase;
      letter-spacing: 0.06em;
      margin-bottom: 4px;
    }

    #sidebar .model-badge .model-name {
      font-size: 0.78rem;
      color: #a5b4fc;
      font-weight: 600;
    }

    #sidebar .model-badge .embed-name {
      font-size: 0.7rem;
      color: #444;
      margin-top: 3px;
    }

    /* ── Main panel ── */
    #main {
      flex: 1;
      display: flex;
      flex-direction: column;
      overflow: hidden;
    }

    /* Top bar */
    #topbar {
      padding: 14px 24px;
      background: #0d0d0d;
      border-bottom: 1px solid #1a1a1a;
      display: flex;
      align-items: center;
      justify-content: space-between;
      flex-shrink: 0;
    }

    #topbar .title-group h1 {
      font-size: 0.95rem;
      font-weight: 700;
      color: #e8e8e8;
      letter-spacing: -0.01em;
    }

    #topbar .title-group p {
      font-size: 0.75rem;
      color: #444;
      margin-top: 2px;
    }

    #topbar .status {
      display: flex;
      align-items: center;
      gap: 6px;
      background: #0d1f12;
      border: 1px solid #1a3a22;
      border-radius: 20px;
      padding: 5px 12px;
      font-size: 0.75rem;
      color: #4ade80;
      font-weight: 500;
    }

    #topbar .status .dot {
      width: 6px; height: 6px;
      border-radius: 50%;
      background: #4ade80;
      animation: blink 2s ease-in-out infinite;
    }

    @keyframes blink {
      0%, 100% { opacity: 1; }
      50% { opacity: 0.3; }
    }

    /* Chat area */
    #chat {
      flex: 1;
      overflow-y: auto;
      padding: 28px 28px 16px;
      display: flex;
      flex-direction: column;
      gap: 20px;
      scroll-behavior: smooth;
    }

    #chat::-webkit-scrollbar { width: 4px; }
    #chat::-webkit-scrollbar-track { background: transparent; }
    #chat::-webkit-scrollbar-thumb { background: #222; border-radius: 4px; }

    /* Message rows */
    .msg-row {
      display: flex;
      gap: 12px;
      align-items: flex-start;
    }

    .msg-row.user-row { flex-direction: row-reverse; }

    /* Avatars */
    .avatar {
      width: 32px; height: 32px;
      border-radius: 50%;
      display: flex; align-items: center; justify-content: center;
      font-size: 14px;
      flex-shrink: 0;
      margin-top: 2px;
    }

    .avatar.bot-avatar {
      background: linear-gradient(135deg, #6366f1, #8b5cf6);
    }

    .avatar.user-avatar {
      background: #1e1e1e;
      border: 1px solid #2a2a2a;
    }

    /* Bubbles */
    .bubble {
      max-width: 70%;
      padding: 13px 16px;
      border-radius: 16px;
      line-height: 1.6;
      font-size: 0.9rem;
      white-space: pre-wrap;
      word-break: break-word;
    }

    .bot-bubble {
      background: #141414;
      border: 1px solid #222;
      border-left: 3px solid #6366f1;
      color: #e0e0e0;
      border-radius: 4px 16px 16px 16px;
    }

    .user-bubble {
      background: #6366f1;
      color: #fff;
      border-radius: 16px 4px 16px 16px;
    }

    /* Sources */
    .sources {
      display: flex;
      flex-wrap: wrap;
      gap: 6px;
      margin-top: 10px;
    }

    .source-chip {
      display: inline-flex;
      align-items: center;
      gap: 4px;
      background: #1a1a2e;
      border: 1px solid #2e2e50;
      color: #a5b4fc;
      font-size: 0.7rem;
      padding: 3px 9px;
      border-radius: 20px;
      font-weight: 500;
    }

    /* Thinking dots */
    .thinking-row .bot-bubble {
      padding: 16px;
    }

    .dots {
      display: flex;
      gap: 5px;
      align-items: center;
      height: 14px;
    }

    .dots span {
      width: 7px; height: 7px;
      border-radius: 50%;
      background: #6366f1;
      animation: bounce 1.2s ease-in-out infinite;
    }

    .dots span:nth-child(2) { animation-delay: 0.2s; }
    .dots span:nth-child(3) { animation-delay: 0.4s; }

    @keyframes bounce {
      0%, 100% { transform: translateY(0); opacity: 0.4; }
      50% { transform: translateY(-5px); opacity: 1; }
    }

    /* Empty state */
    #empty {
      flex: 1;
      display: flex;
      flex-direction: column;
      align-items: center;
      justify-content: center;
      gap: 12px;
      color: #333;
      pointer-events: none;
    }

    #empty .empty-icon { font-size: 40px; }
    #empty p { font-size: 0.85rem; }

    /* Input bar */
    #footer {
      padding: 16px 24px 20px;
      background: #0d0d0d;
      border-top: 1px solid #1a1a1a;
      display: flex;
      gap: 10px;
      align-items: flex-end;
      flex-shrink: 0;
    }

    #input-wrap {
      flex: 1;
      display: flex;
      align-items: flex-end;
      background: #111;
      border: 1px solid #252525;
      border-radius: 14px;
      padding: 10px 14px;
      transition: border-color 0.15s;
    }

    #input-wrap:focus-within { border-color: #6366f1; }

    #input {
      flex: 1;
      background: transparent;
      border: none;
      outline: none;
      color: #e8e8e8;
      font-size: 0.9rem;
      resize: none;
      line-height: 1.5;
      max-height: 120px;
      overflow-y: auto;
      font-family: inherit;
    }

    #input::placeholder { color: #383838; }

    #send {
      width: 38px; height: 38px;
      background: #6366f1;
      border: none;
      border-radius: 10px;
      color: #fff;
      cursor: pointer;
      display: flex; align-items: center; justify-content: center;
      flex-shrink: 0;
      transition: background 0.15s, opacity 0.15s;
    }

    #send:hover { background: #5254cc; }
    #send:disabled { opacity: 0.35; cursor: not-allowed; }

    #send svg { width: 16px; height: 16px; }
  </style>
</head>
<body>

  <!-- Sidebar -->
  <div id="sidebar">
    <div class="logo">
      <div class="icon">🔍</div>
      <span>RAG Chat</span>
    </div>
    <nav>
      <a class="active">
        <span class="nav-icon">💬</span> Chat
      </a>
      <a>
        <span class="nav-icon">📄</span> Documents
      </a>
      <a>
        <span class="nav-icon">⚙️</span> Settings
      </a>
    </nav>
    <div class="sidebar-footer">
      <div class="model-badge">
        <div class="model-label">Chat Model</div>
        <div class="model-name">gemini-2.0-flash (free)</div>
        <div class="embed-name">Gemini Embedding 2</div>
      </div>
    </div>
  </div>

  <!-- Main -->
  <div id="main">
    <div id="topbar">
      <div class="title-group">
        <h1>Document Chat Assistant</h1>
        <p>Powered by Gemini Embeddings + Gemini 2.0 Flash · Pinecone</p>
      </div>
      <div class="status">
        <div class="dot"></div>
        Live
      </div>
    </div>

    <div id="chat">
      <div id="empty">
        <div class="empty-icon">🗂️</div>
        <p>Ask anything about your ingested documents</p>
      </div>
    </div>

    <div id="footer">
      <div id="input-wrap">
        <textarea id="input" placeholder="Ask something about your documents…" rows="1"></textarea>
      </div>
      <button id="send" onclick="sendMsg()">
        <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round">
          <line x1="22" y1="2" x2="11" y2="13"></line>
          <polygon points="22 2 15 22 11 13 2 9 22 2"></polygon>
        </svg>
      </button>
    </div>
  </div>

  <script>
    const chat = document.getElementById('chat');
    const empty = document.getElementById('empty');
    const input = document.getElementById('input');
    const btn = document.getElementById('send');

    input.addEventListener('keydown', e => {
      if (e.key === 'Enter' && !e.shiftKey) { e.preventDefault(); sendMsg(); }
    });

    input.addEventListener('input', () => {
      input.style.height = 'auto';
      input.style.height = Math.min(input.scrollHeight, 120) + 'px';
    });

    function addMessage(role, text, sources) {
      if (empty) empty.style.display = 'none';

      const row = document.createElement('div');
      row.className = 'msg-row ' + (role === 'user' ? 'user-row' : 'bot-row');

      const avatar = document.createElement('div');
      avatar.className = 'avatar ' + (role === 'user' ? 'user-avatar' : 'bot-avatar');
      avatar.textContent = role === 'user' ? '👤' : '🤖';

      const bubble = document.createElement('div');
      bubble.className = 'bubble ' + (role === 'user' ? 'user-bubble' : 'bot-bubble');
      bubble.textContent = text;

      if (sources && sources.length) {
        const sourcesDiv = document.createElement('div');
        sourcesDiv.className = 'sources';
        sources.forEach(s => {
          const chip = document.createElement('span');
          chip.className = 'source-chip';
          chip.textContent = '📎 ' + s;
          sourcesDiv.appendChild(chip);
        });
        bubble.appendChild(sourcesDiv);
      }

      row.appendChild(avatar);
      row.appendChild(bubble);
      chat.appendChild(row);
      chat.scrollTop = chat.scrollHeight;
      return row;
    }

    function addThinking() {
      if (empty) empty.style.display = 'none';

      const row = document.createElement('div');
      row.className = 'msg-row bot-row thinking-row';

      const avatar = document.createElement('div');
      avatar.className = 'avatar bot-avatar';
      avatar.textContent = '🤖';

      const bubble = document.createElement('div');
      bubble.className = 'bubble bot-bubble';

      const dots = document.createElement('div');
      dots.className = 'dots';
      dots.innerHTML = '<span></span><span></span><span></span>';
      bubble.appendChild(dots);

      row.appendChild(avatar);
      row.appendChild(bubble);
      chat.appendChild(row);
      chat.scrollTop = chat.scrollHeight;
      return row;
    }

    function addError(msg) {
      const row = document.createElement('div');
      row.className = 'msg-row bot-row';

      const avatar = document.createElement('div');
      avatar.className = 'avatar bot-avatar';
      avatar.textContent = '🤖';

      const bubble = document.createElement('div');
      bubble.className = 'bubble bot-bubble';
      bubble.style.borderLeftColor = '#f87171';
      bubble.style.color = '#f87171';
      bubble.textContent = '⚠ ' + msg;

      row.appendChild(avatar);
      row.appendChild(bubble);
      chat.appendChild(row);
      chat.scrollTop = chat.scrollHeight;
    }

    async function sendMsg() {
      const text = input.value.trim();
      if (!text) return;
      input.value = '';
      input.style.height = 'auto';
      btn.disabled = true;

      addMessage('user', text);
      const thinkingRow = addThinking();

      try {
        const res = await fetch('/chat', {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({ message: text }),
        });
        const data = await res.json();
        chat.removeChild(thinkingRow);
        if (!res.ok || data.error) {
          addError(data.error || `Server error ${res.status}`);
        } else {
          addMessage('bot', data.answer, data.sources);
        }
      } catch (err) {
        chat.removeChild(thinkingRow);
        addError('Network error — could not reach the server.');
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

        # Generate answer via OpenRouter (free model)
        openrouter_key = os.getenv("OPENROUTER_API_KEY", "")
        if not openrouter_key:
            return jsonify({"error": "OPENROUTER_API_KEY is not set in .env"}), 500

        client = OpenAI(
            base_url="https://openrouter.ai/api/v1",
            api_key=openrouter_key,
        )
        response = client.chat.completions.create(
            model="openai/gpt-oss-20b:free",
            max_tokens=4096,
            messages=[
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": f"Context:\n{context}\n\nQuestion: {message}"},
            ],
        )

        answer = response.choices[0].message.content or ""
        return jsonify({"answer": answer, "sources": sources})

    except Exception as e:
        traceback.print_exc()  # full traceback in terminal
        return jsonify({"error": str(e)}), 500


if __name__ == "__main__":
    settings.validate()
    print("RAG Chat running at http://localhost:5000")
    app.run(debug=True, port=5000)
