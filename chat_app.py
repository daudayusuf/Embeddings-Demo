"""
chat_app.py — Simple chat web app for querying the multimodal knowledge base.

Uses Gemini embeddings for retrieval and Claude Sonnet via OpenRouter for answers.

Usage:
    python chat_app.py
    Then open http://localhost:5000
"""

import json
import os

from dotenv import load_dotenv
from flask import Flask, render_template_string, request, jsonify
from google import genai
from google.genai import types
from openai import OpenAI
from pinecone import Pinecone

load_dotenv()

app = Flask(__name__)

# Config
INDEX_NAME = "multimodal-embeddings"
DIMENSION = 768
CHAT_MODEL = "anthropic/claude-sonnet-4"
TOP_K = 5

# Initialize clients
gemini_client = genai.Client(api_key=os.getenv("GEMINI_API_KEY"))
pc = Pinecone(api_key=os.getenv("PINECONE_API_KEY"))
index = pc.Index(INDEX_NAME)
llm = OpenAI(
    base_url="https://openrouter.ai/api/v1",
    api_key=os.getenv("OPENROUTER_API_KEY"),
)

HTML_TEMPLATE = r"""
<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>Knowledge Base Chat</title>
    <link rel="preconnect" href="https://fonts.googleapis.com">
    <link href="https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600&display=swap" rel="stylesheet">
    <style>
        *, *::before, *::after { margin: 0; padding: 0; box-sizing: border-box; }

        :root {
            --bg: #0b0b0f;
            --surface: #141418;
            --surface-2: #1c1c22;
            --border: #2a2a32;
            --text: #ececf1;
            --text-dim: #8e8ea0;
            --accent: #6c63ff;
            --accent-hover: #5a52e0;
            --user-bg: #1e1e2e;
            --green: #10b981;
        }

        body {
            font-family: 'Inter', -apple-system, sans-serif;
            background: var(--bg);
            color: var(--text);
            height: 100vh;
            display: flex;
            flex-direction: column;
            overflow: hidden;
        }

        /* ── Header ── */
        .header {
            display: flex;
            align-items: center;
            gap: 12px;
            padding: 14px 24px;
            background: var(--surface);
            border-bottom: 1px solid var(--border);
            flex-shrink: 0;
        }

        .header-icon {
            width: 36px; height: 36px;
            background: linear-gradient(135deg, var(--accent), #a78bfa);
            border-radius: 10px;
            display: grid; place-items: center;
            font-size: 18px;
        }

        .header h1 { font-size: 16px; font-weight: 600; }
        .header .sub { font-size: 12px; color: var(--text-dim); margin-top: 1px; }

        /* ── Chat area ── */
        .chat {
            flex: 1;
            overflow-y: auto;
            padding: 32px 16px;
            scroll-behavior: smooth;
        }

        .chat::-webkit-scrollbar { width: 6px; }
        .chat::-webkit-scrollbar-track { background: transparent; }
        .chat::-webkit-scrollbar-thumb { background: var(--border); border-radius: 3px; }

        .msg-wrap {
            max-width: 680px;
            margin: 0 auto 20px;
            display: flex;
            gap: 12px;
            animation: fadeIn 0.25s ease;
        }

        @keyframes fadeIn {
            from { opacity: 0; transform: translateY(6px); }
            to { opacity: 1; transform: translateY(0); }
        }

        .avatar {
            width: 32px; height: 32px;
            border-radius: 8px;
            display: grid; place-items: center;
            font-size: 14px;
            flex-shrink: 0;
            margin-top: 2px;
        }

        .avatar.user-av { background: var(--user-bg); border: 1px solid var(--border); }
        .avatar.ai-av { background: linear-gradient(135deg, var(--accent), #a78bfa); }

        .msg-body { flex: 1; min-width: 0; }

        .msg-role {
            font-size: 13px;
            font-weight: 600;
            margin-bottom: 4px;
        }

        .msg-role.user-role { color: var(--text); }
        .msg-role.ai-role { color: #a78bfa; }

        .msg-text {
            font-size: 14px;
            line-height: 1.7;
            color: var(--text);
            white-space: pre-wrap;
            word-break: break-word;
        }

        /* ── Sources ── */
        .sources {
            display: flex;
            flex-wrap: wrap;
            gap: 6px;
            margin-top: 10px;
        }

        .src-tag {
            font-size: 11px;
            padding: 3px 8px;
            border-radius: 6px;
            background: var(--surface-2);
            border: 1px solid var(--border);
            color: var(--text-dim);
        }

        .src-tag .mod { color: var(--accent); font-weight: 600; text-transform: uppercase; }

        /* ── Thinking indicator ── */
        .thinking {
            display: none;
            max-width: 680px;
            margin: 0 auto;
            padding: 0 16px 20px;
        }

        .thinking.active { display: flex; gap: 12px; align-items: center; }

        .thinking-dots { display: flex; gap: 4px; }
        .thinking-dots span {
            width: 6px; height: 6px;
            background: var(--accent);
            border-radius: 50%;
            animation: bounce 1.4s infinite ease-in-out;
        }
        .thinking-dots span:nth-child(2) { animation-delay: 0.16s; }
        .thinking-dots span:nth-child(3) { animation-delay: 0.32s; }

        @keyframes bounce {
            0%, 80%, 100% { opacity: 0.25; transform: scale(0.8); }
            40% { opacity: 1; transform: scale(1); }
        }

        .thinking-label { font-size: 13px; color: var(--text-dim); }

        /* ── Input ── */
        .input-bar {
            padding: 16px;
            background: var(--surface);
            border-top: 1px solid var(--border);
            flex-shrink: 0;
        }

        .input-row {
            max-width: 680px;
            margin: 0 auto;
            display: flex;
            gap: 10px;
            align-items: center;
            background: var(--surface-2);
            border: 1px solid var(--border);
            border-radius: 12px;
            padding: 4px 4px 4px 16px;
            transition: border-color 0.2s;
        }

        .input-row:focus-within { border-color: var(--accent); }

        .input-row input {
            flex: 1;
            background: transparent;
            border: none;
            outline: none;
            color: var(--text);
            font-family: inherit;
            font-size: 14px;
            padding: 8px 0;
        }

        .input-row input::placeholder { color: var(--text-dim); }

        .send-btn {
            width: 38px; height: 38px;
            border: none;
            border-radius: 9px;
            background: var(--accent);
            color: #fff;
            cursor: pointer;
            display: grid; place-items: center;
            transition: background 0.15s;
            flex-shrink: 0;
        }

        .send-btn:hover { background: var(--accent-hover); }
        .send-btn:disabled { background: var(--border); cursor: default; }

        .send-btn svg { width: 18px; height: 18px; }

        /* ── Empty state ── */
        .empty {
            max-width: 680px;
            margin: 0 auto;
            text-align: center;
            padding-top: 15vh;
        }

        .empty-icon {
            width: 56px; height: 56px;
            margin: 0 auto 16px;
            background: linear-gradient(135deg, var(--accent), #a78bfa);
            border-radius: 16px;
            display: grid; place-items: center;
            font-size: 26px;
        }

        .empty h2 { font-size: 18px; font-weight: 600; margin-bottom: 6px; }
        .empty p { font-size: 13px; color: var(--text-dim); line-height: 1.6; }
    </style>
</head>
<body>

<div class="header">
    <div class="header-icon">&#x1F50D;</div>
    <div>
        <h1>Knowledge Base Chat</h1>
        <div class="sub">Gemini Embeddings + Claude Sonnet &middot; Text, Images & Video</div>
    </div>
</div>

<div class="chat" id="chat">
    <div class="empty" id="empty">
        <div class="empty-icon">&#x2728;</div>
        <h2>Ask your knowledge base anything</h2>
        <p>Your embedded text, images, and videos are searchable.<br>Try asking about the content you've stored.</p>
    </div>
</div>

<div class="thinking" id="thinking">
    <div class="thinking-dots"><span></span><span></span><span></span></div>
    <div class="thinking-label">Searching &amp; generating answer...</div>
</div>

<div class="input-bar">
    <div class="input-row">
        <input type="text" id="query" placeholder="Ask a question..." autofocus />
        <button class="send-btn" id="send" onclick="sendQuery()">
            <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.5" stroke-linecap="round" stroke-linejoin="round"><line x1="22" y1="2" x2="11" y2="13"/><polygon points="22 2 15 22 11 13 2 9 22 2"/></svg>
        </button>
    </div>
</div>

<script>
const chatEl = document.getElementById('chat');
const inputEl = document.getElementById('query');
const sendBtn = document.getElementById('send');
const thinkingEl = document.getElementById('thinking');
const emptyEl = document.getElementById('empty');

inputEl.addEventListener('keydown', e => {
    if (e.key === 'Enter' && !sendBtn.disabled) sendQuery();
});

async function sendQuery() {
    const q = inputEl.value.trim();
    if (!q) return;

    if (emptyEl) emptyEl.remove();
    addMsg('user', q);
    inputEl.value = '';
    sendBtn.disabled = true;
    thinkingEl.classList.add('active');

    try {
        const res = await fetch('/api/chat', {
            method: 'POST',
            headers: {'Content-Type': 'application/json'},
            body: JSON.stringify({query: q}),
        });
        const data = await res.json();
        if (data.error) {
            addMsg('ai', 'Error: ' + data.error);
        } else {
            addMsg('ai', data.answer, data.sources);
        }
    } catch (err) {
        addMsg('ai', 'Connection error: ' + err.message);
    } finally {
        sendBtn.disabled = false;
        thinkingEl.classList.remove('active');
    }
}

function addMsg(role, text, sources) {
    const wrap = document.createElement('div');
    wrap.className = 'msg-wrap';

    const isUser = role === 'user';
    const avClass = isUser ? 'user-av' : 'ai-av';
    const avIcon = isUser ? '&#x1F464;' : '&#x2728;';
    const roleClass = isUser ? 'user-role' : 'ai-role';
    const roleName = isUser ? 'You' : 'Sonnet';

    let html = `<div class="avatar ${avClass}">${avIcon}</div>`;
    html += `<div class="msg-body">`;
    html += `<div class="msg-role ${roleClass}">${roleName}</div>`;
    html += `<div class="msg-text">${esc(text)}</div>`;

    if (sources && sources.length) {
        html += `<div class="sources">`;
        sources.forEach(s => {
            const name = s.source.split('/').pop().split('\\').pop();
            const pct = (s.score * 100).toFixed(0);
            html += `<span class="src-tag"><span class="mod">${s.modality}</span> ${esc(name)} ${pct}%</span>`;
        });
        html += `</div>`;
    }

    html += `</div>`;
    wrap.innerHTML = html;
    chatEl.appendChild(wrap);
    chatEl.scrollTop = chatEl.scrollHeight;
}

function esc(t) {
    const d = document.createElement('div');
    d.textContent = t;
    return d.innerHTML;
}
</script>
</body>
</html>
"""


@app.route("/")
def home():
    return render_template_string(HTML_TEMPLATE)


@app.route("/api/chat", methods=["POST"])
def chat_endpoint():
    data = request.get_json()
    query = data.get("query", "").strip()

    if not query:
        return jsonify({"error": "Empty query"}), 400

    try:
        # Step 1: Embed query
        embed_result = gemini_client.models.embed_content(
            model="gemini-embedding-2-preview",
            contents=query,
            config=types.EmbedContentConfig(
                task_type="RETRIEVAL_QUERY",
                output_dimensionality=DIMENSION,
            ),
        )
        query_vector = embed_result.embeddings[0].values

        # Step 2: Search Pinecone
        results = index.query(
            vector=query_vector,
            top_k=TOP_K,
            include_metadata=True,
        )

        if not results.matches:
            return jsonify({
                "answer": "No relevant content found in the knowledge base.",
                "sources": [],
            })

        # Step 3: Build context
        context_parts = []
        sources = []
        for i, match in enumerate(results.matches, 1):
            meta = match.metadata
            modality = meta.get("modality", "unknown")
            source = meta.get("source", "unknown")
            preview = meta.get("text_preview", "")
            score = match.score

            entry = f"[{i}] Type: {modality} | Source: {source} | Relevance: {score:.4f}"
            if preview:
                entry += f"\n    Content: {preview}"
            context_parts.append(entry)

            sources.append({
                "id": match.id,
                "score": score,
                "modality": modality,
                "source": source,
            })

        context = "\n\n".join(context_parts)

        # Step 4: Generate answer via OpenRouter
        system_prompt = (
            "You are a helpful assistant answering questions based on retrieved content from a "
            "multimodal knowledge base containing text, images, and videos. Use the provided context "
            "to answer the user's question. Reference the source numbers [1], [2], etc. when citing. "
            "If the context doesn't contain enough information, say so honestly."
        )

        response = llm.chat.completions.create(
            model=CHAT_MODEL,
            max_tokens=2000,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": f"Context from knowledge base:\n\n{context}\n\nQuestion: {query}"},
            ],
        )

        answer = response.choices[0].message.content

        return jsonify({"answer": answer, "sources": sources})

    except Exception as e:
        return jsonify({"error": str(e)}), 500


if __name__ == "__main__":
    print("\n  Knowledge Base Chat")
    print("  http://localhost:5000\n")
    app.run(host="0.0.0.0", port=5000, debug=False)
