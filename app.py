"""
AI Document Analysis Agent
Course project option 2: upload documents, extract information,
answer questions, and reference supporting passages.

Pipeline: extract -> chunk -> embed -> retrieve -> generate (grounded + cited)
Resilience: exponential backoff, model failover, and automatic
            provider failover from Gemini to Groq.
"""

import io
import re
import time

import numpy as np
import requests
import streamlit as st
import docx
from pypdf import PdfReader
from google import genai
from google.genai import types

# ============================================================
# CONFIG
# ============================================================
# Retired models still appear in models.list() but return 404 NOT_FOUND,
# so they are blacklisted and never used as fallbacks.
DEAD_MODELS = {
    "gemini-2.5-flash",
    "gemini-2.0-flash",
    "gemini-1.5-flash",
    "gemini-1.5-pro",
}
PREFERRED_CHAT_MODELS = [
    "gemini-3.8-flash",
    "gemini-flash-lite-latest",
    "gemini-flash-latest",
]
PREFERRED_EMB_MODELS = [
    "gemini-embedding-001",
    "text-embedding-004",
]

# Fallback provider (separate quota, separate servers)
GROQ_URL = "https://api.groq.com/openai/v1/chat/completions"
GROQ_MODELS = [
    "llama-3.3-70b-versatile",
    "openai/gpt-oss-120b",
    "llama-3.1-8b-instant",
]

EMB_DIM = 768
CHUNK_SIZE = 1200
CHUNK_OVERLAP = 200
TOP_K = 5
MAX_RETRIES = 4
BUSY_SIGNALS = ("503", "UNAVAILABLE", "overloaded", "500", "INTERNAL")
QUOTA_SIGNALS = ("429", "RESOURCE_EXHAUSTED", "quota")
MISSING_SIGNALS = ("404", "NOT_FOUND")

st.set_page_config(page_title="AI Document Analysis Agent",
                   page_icon="📄", layout="wide")


# ============================================================
# CLIENTS AND MODEL DISCOVERY
# ============================================================
@st.cache_resource
def get_client():
    return genai.Client(api_key=st.secrets["GEMINI_API_KEY"])


client = get_client()


@st.cache_resource(show_spinner="Detecting available models…")
def resolve_models():
    """Ask the API which models this key can actually use."""
    try:
        available = {m.name.split("/")[-1] for m in client.models.list()}
    except Exception:
        return PREFERRED_CHAT_MODELS[0], PREFERRED_EMB_MODELS[0]

    chat = next(
        (m for m in PREFERRED_CHAT_MODELS if m in available),
        next(
            (m for m in sorted(available)
             if "flash" in m and m not in DEAD_MODELS),
            PREFERRED_CHAT_MODELS[0],
        ),
    )
    emb = next(
        (m for m in PREFERRED_EMB_MODELS if m in available),
        next(
            (m for m in sorted(available) if "embedding" in m),
            PREFERRED_EMB_MODELS[0],
        ),
    )
    return chat, emb


CHAT_MODEL, EMB_MODEL = resolve_models()
GROQ_KEY = st.secrets.get("GROQ_API_KEY", "")


# ============================================================
# 1. EXTRACT -> [(page_number, text)]
# ============================================================
def extract_pages(file_obj, file_name):
    name = file_name.lower()

    if name.endswith(".pdf"):
        reader = PdfReader(file_obj)
        return [(i + 1, page.extract_text() or "")
                for i, page in enumerate(reader.pages)]

    if name.endswith(".docx"):
        document = docx.Document(file_obj)
        parts = [p.text for p in document.paragraphs if p.text.strip()]
        for table in document.tables:
            for row in table.rows:
                parts.append(" | ".join(cell.text for cell in row.cells))
        return [(1, "\n".join(parts))]

    return [(1, file_obj.read().decode("utf-8", errors="ignore"))]


# ============================================================
# 2. CHUNK (page numbers are preserved -> real citations)
# ============================================================
def chunk_pages(pages):
    chunks = []
    step = CHUNK_SIZE - CHUNK_OVERLAP

    for page_no, text in pages:
        text = re.sub(r"[ \t]+", " ", text)
        text = re.sub(r"\n{2,}", "\n", text).strip()
        if not text:
            continue
        for start in range(0, len(text), step):
            piece = text[start:start + CHUNK_SIZE].strip()
            if len(piece) >= 80:
                chunks.append({"page": page_no, "text": piece})

    return chunks


# ============================================================
# 3. EMBED (with retry on transient server errors)
# ============================================================
def embed_texts(texts, task_type):
    last_error = ""

    for attempt in range(MAX_RETRIES):
        try:
            res = client.models.embed_content(
                model=EMB_MODEL,
                contents=texts,
                config=types.EmbedContentConfig(
                    task_type=task_type,
                    output_dimensionality=EMB_DIM,
                ),
            )
            vectors = np.array([e.values for e in res.embeddings],
                               dtype="float32")
            norms = np.linalg.norm(vectors, axis=1, keepdims=True)
            return vectors / np.clip(norms, 1e-9, None)

        except Exception as exc:
            last_error = str(exc)
            if any(s in last_error for s in BUSY_SIGNALS):
                time.sleep(min(2 ** attempt, 8))
                continue
            raise

    raise RuntimeError(f"Embedding failed after retries: {last_error[:200]}")


@st.cache_data(show_spinner="Indexing document…", ttl=3600)
def build_index(file_bytes: bytes, file_name: str):
    pages = extract_pages(io.BytesIO(file_bytes), file_name)
    chunks = chunk_pages(pages)
    if not chunks:
        return [], None

    batches = [
        embed_texts([c["text"] for c in chunks[i:i + 50]],
                    "RETRIEVAL_DOCUMENT")
        for i in range(0, len(chunks), 50)
    ]
    return chunks, np.vstack(batches)


# ============================================================
# 4. RETRIEVE (cosine similarity — no vector DB needed)
# ============================================================
def retrieve(query, chunks, vectors, k=TOP_K):
    query_vec = embed_texts([query], "RETRIEVAL_QUERY")[0]
    scores = vectors @ query_vec
    top = np.argsort(scores)[::-1][:k]
    return [{**chunks[i], "score": float(scores[i])} for i in top]


# ============================================================
# 5. ANSWER (grounded, cited, provider-failover)
# ============================================================
SYSTEM_PROMPT = """You are a precise document analysis agent.

RULES:
1. Answer ONLY using the provided CONTEXT. Never use outside knowledge.
2. Cite every factual claim inline as [Source N].
3. If the answer is not in the CONTEXT, reply exactly:
   "Not found in the document."
4. Be concise. Use bullet points for lists.
5. Finish with a "Supporting passages" section quoting the exact sentences
   you relied on, each labelled with its [Source N] and page number.
"""


def build_payload(question, context_chunks):
    context = "\n\n".join(
        f"[Source {i + 1}] (page {c['page']})\n{c['text']}"
        for i, c in enumerate(context_chunks)
    )
    return f"CONTEXT:\n{context}\n\nQUESTION: {question}"


def ask_gemini(payload, status):
    """Try Gemini with backoff and model failover. Returns (text, model) or None."""
    global CHAT_MODEL

    candidates = [CHAT_MODEL] + [m for m in PREFERRED_CHAT_MODELS
                                 if m != CHAT_MODEL]
    candidates = [m for m in candidates if m not in DEAD_MODELS]

    config = types.GenerateContentConfig(
        system_instruction=SYSTEM_PROMPT, temperature=0.2)

    for model in candidates:
        for attempt in range(MAX_RETRIES):
            try:
                resp = client.models.generate_content(
                    model=model, config=config, contents=payload)
                CHAT_MODEL = model
                return resp.text, f"gemini / {model}"

            except Exception as exc:
                msg = str(exc)

                if any(s in msg for s in BUSY_SIGNALS):
                    wait = min(2 ** attempt, 8)
                    status.info(
                        f"⏳ `{model}` is busy — retrying in {wait}s "
                        f"(attempt {attempt + 2}/{MAX_RETRIES})…")
                    time.sleep(wait)
                    continue

                if any(s in msg for s in QUOTA_SIGNALS):
                    status.warning("Gemini quota reached — switching provider…")
                    return None

                if any(s in msg for s in MISSING_SIGNALS):
                    break

                status.warning(f"Gemini error — switching provider…")
                return None

    status.warning("Gemini unavailable — switching provider…")
    return None


def ask_groq(payload, status):
    """Fallback provider: separate company, separate quota. Returns (text, model) or None."""
    if not GROQ_KEY:
        return None

    for model in GROQ_MODELS:
        try:
            resp = requests.post(
                GROQ_URL,
                timeout=90,
                headers={"Authorization": f"Bearer {GROQ_KEY}",
                         "Content-Type": "application/json"},
                json={
                    "model": model,
                    "temperature": 0.2,
                    "messages": [
                        {"role": "system", "content": SYSTEM_PROMPT},
                        {"role": "user", "content": payload},
                    ],
                },
            )
            if resp.status_code == 200:
                text = resp.json()["choices"][0]["message"]["content"]
                return text, f"groq / {model}"
            status.info(f"Groq `{model}` unavailable — trying next…")
        except Exception:
            continue

    return None


def answer_question(question, context_chunks):
    """Returns the grounded answer, falling back across providers as needed."""
    payload = build_payload(question, context_chunks)
    status = st.empty()

    for provider in (ask_gemini, ask_groq):
        result = provider(payload, status)
        if result:
            status.empty()
            st.session_state["last_provider"] = result[1]
            return result[0]

    status.empty()
    st.session_state["last_provider"] = "none"

    if not GROQ_KEY:
        return (
            "⏳ **Gemini is unavailable** (daily free quota reached or servers "
            "overloaded).\n\n"
            "**Fix in 2 minutes:** get a free key at "
            "https://console.groq.com/keys and add it to "
            "`.streamlit/secrets.toml` as `GROQ_API_KEY = \"gsk_...\"`. "
            "The agent will then fail over automatically.\n\n"
            "Retrieval still works — open the passages panel below to see the "
            "evidence that was found."
        )

    return (
        "⏳ **Both providers are unavailable right now.** Gemini is out of "
        "quota or overloaded and Groq did not respond. Wait ~60 seconds and "
        "try again.\n\n"
        "Retrieval still works — open the passages panel below."
    )


# ============================================================
# AUTO-EXTRACT (adapts to any document type)
# ============================================================
EXTRACT_QUERY = (
    "document title purpose scope audience main topics sections key terms "
    "definitions entities organisations people dates deadlines amounts "
    "figures requirements obligations conclusions recommendations"
)

EXTRACT_PROMPT = """Produce a structured brief of this document.

First state **Document type** (e.g. glossary, contract, report, research paper,
policy, manual) and **Title**.

Then include ONLY the headings below that are genuinely supported by the
context. Silently omit any heading with no evidence — do not write
"Not found" under a heading, and do not mention that you omitted anything.

- **Purpose & intended audience**
- **Main topics / sections covered**
- **Key terms & definitions** (up to 5, one line each)
- **Key entities** (people, organisations, roles)
- **Important dates & deadlines**
- **Key figures & amounts**
- **Requirements / obligations**
- **Main takeaways** (3-5 bullets)

Cite every claim as [Source N]. End with the "Supporting passages" section."""


# ============================================================
# UI HELPERS
# ============================================================
def show_passages(context_chunks):
    with st.expander(f"📎 Retrieved passages (top {len(context_chunks)})"):
        for i, c in enumerate(context_chunks):
            st.caption(f"**[Source {i + 1}] — page {c['page']} — "
                       f"relevance {c['score']:.3f}**")
            st.text(c["text"][:600] + ("…" if len(c["text"]) > 600 else ""))
            st.divider()


# ============================================================
# UI
# ============================================================
st.title("📄 AI Document Analysis Agent")
st.caption("Upload a document → extract information → ask questions → "
           "get cited answers.")

with st.sidebar:
    st.header("Pipeline")
    st.markdown(
        "1. **Extract** text (PDF / DOCX / TXT / MD)\n"
        f"2. **Chunk** {CHUNK_SIZE} chars / {CHUNK_OVERLAP} overlap, page-tracked\n"
        f"3. **Embed** `{EMB_MODEL}`\n"
        f"4. **Retrieve** top-{TOP_K} cosine similarity\n"
        f"5. **Answer** grounded + cited, with provider failover"
    )
    st.divider()
    st.caption("**Providers**")
    st.code(f"primary:  gemini / {CHAT_MODEL}\n"
            f"fallback: {'groq (configured)' if GROQ_KEY else 'groq (NOT set)'}\n"
            f"embed:    {EMB_MODEL}", language="text")
    if st.session_state.get("last_provider"):
        st.caption(f"Last answer served by: `{st.session_state['last_provider']}`")
    if not GROQ_KEY:
        st.warning("Add `GROQ_API_KEY` to secrets.toml for outage protection.",
                   icon="⚠️")
    if st.button("🔄 Re-detect models"):
        resolve_models.clear()
        st.rerun()
    st.divider()
    if st.button("🗑️ Reset conversation"):
        st.session_state.pop("messages", None)
        st.rerun()

uploaded = st.file_uploader("Upload a document",
                            type=["pdf", "docx", "txt", "md"])

if not uploaded:
    st.info("👆 Upload a PDF, DOCX, TXT or MD file to begin.")
    st.stop()

try:
    chunks, vectors = build_index(uploaded.getvalue(), uploaded.name)
except Exception as exc:
    st.error(f"Indexing failed: {str(exc)[:300]}")
    st.info("If this mentions quota or 429, the Gemini embedding allowance is "
            "exhausted for now. Wait and try again — embeddings are cached, so "
            "a successful index only has to happen once per document.")
    st.stop()

if not chunks:
    st.error("No extractable text found — the PDF may be a scanned image.")
    st.stop()

col1, col2, col3 = st.columns(3)
col1.metric("Document", uploaded.name[:22])
col2.metric("Passages indexed", len(chunks))
col3.metric("Pages", max(c["page"] for c in chunks))

if st.button("🔍 Auto-extract key information", type="primary"):
    with st.spinner("Analysing document…"):
        ctx = retrieve(EXTRACT_QUERY, chunks, vectors, k=8)
        reply = answer_question(EXTRACT_PROMPT, ctx)
    st.markdown(reply)
    show_passages(ctx)

st.divider()
st.subheader("💬 Ask about the document")

st.session_state.setdefault("messages", [])
for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

if prompt := st.chat_input("e.g. What does 'affordance' mean?"):
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    with st.chat_message("assistant"):
        with st.spinner("Searching document…"):
            ctx = retrieve(prompt, chunks, vectors)
            reply = answer_question(prompt, ctx)
        st.markdown(reply)
        show_passages(ctx)

    st.session_state.messages.append({"role": "assistant", "content": reply})