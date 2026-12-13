"""Bank Credit Card Terms Bot - RAG chatbot (FastAPI + ChromaDB + Sentence-Transformers + Groq)."""
import io
import logging
import os
import re
import threading
import uuid
from collections import Counter
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Dict, List

import chromadb
from chromadb.config import Settings
from dotenv import load_dotenv
from fastapi import FastAPI, File, HTTPException, Request, UploadFile
from fastapi.responses import HTMLResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
from pydantic import BaseModel
from pypdf import PdfReader

BASE_DIR = Path(__file__).resolve().parent
load_dotenv(BASE_DIR / ".env")
load_dotenv(BASE_DIR.parent / ".env")  # shared .env at the project root

# ------------------------------------------------------------------ config
APP_TITLE = "Bank Credit Card Terms Bot"
APP_SUBTITLE = "Fees, interest rates, rewards, eligibility and card benefits from the T&C document"
EXAMPLES = ['What are the joining fee and annual fee?', 'How are rewards points earned?', 'What is the interest rate on cash advances?', 'Who is eligible for this card?']
SLUG = "creditcard"

GROQ_MODEL = os.getenv("GROQ_MODEL", "llama-3.3-70b-versatile")
EMBED_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
CHUNK_SIZE = 800          # characters
CHUNK_OVERLAP = 150       # characters
TOP_K = 5
MAX_PDF_BYTES = 20 * 1024 * 1024
MAX_QUERY_CHARS = 1000
MAX_HISTORY_TURNS = 6     # user/assistant pairs sent to the LLM (system prompt always first)

SYSTEM_PROMPT = (BASE_DIR / "rag_prompt.txt").read_text(encoding="utf-8").strip()
log = logging.getLogger("rag")
logging.basicConfig(level=logging.INFO)


# ------------------------------------------------------------------ embeddings
_embedder = None


def embed(texts: List[str]) -> List[List[float]]:
    """Normalised sentence embeddings (cosine similarity == dot product)."""
    global _embedder
    if _embedder is None:
        from sentence_transformers import SentenceTransformer
        _embedder = SentenceTransformer(EMBED_MODEL)
    return _embedder.encode(texts, normalize_embeddings=True, batch_size=32,
                            show_progress_bar=False).tolist()


# ------------------------------------------------------------------ PDF processing
def extract_pages(data: bytes) -> List[str]:
    """Extract text page-wise (index 0 == page 1)."""
    try:
        reader = PdfReader(io.BytesIO(data))
        if reader.is_encrypted and not reader.decrypt(""):
            raise HTTPException(400, "The PDF is password protected and cannot be read.")
        if len(reader.pages) == 0:
            raise HTTPException(400, "The PDF has no pages.")
        return [(p.extract_text() or "") for p in reader.pages]
    except HTTPException:
        raise
    except Exception as exc:
        log.warning("PDF parse failure: %s", exc)
        raise HTTPException(400, "The PDF appears to be corrupted or unreadable.")


PAGE_NUM_RE = re.compile(r"^(page\s*)?\d+(\s*(of|/)\s*\d+)?$", re.I)
BULLET_RE = re.compile(r"^([-\u2022*\u25aa\u25cf]|\d+[.)]|[a-z][.)])\s+", re.I)


def _norm(line: str) -> str:
    return re.sub(r"\d+", "#", line.strip().lower())


def clean_pages(raw_pages: List[str]) -> List[str]:
    """Remove repeated headers/footers & page numbers, fix wrapped lines/whitespace."""
    pages_lines = [[re.sub(r"[ \t\u00a0]+", " ", l).strip()
                    for l in (p or "").replace("\x00", " ").splitlines()] for p in raw_pages]
    n = len(pages_lines)
    counter: Counter = Counter()
    for lines in pages_lines:
        edge = [l for l in lines if l]
        for l in set(edge[:3] + edge[-3:]):
            if len(l) < 120:
                counter[_norm(l)] += 1
    threshold = max(2, int(0.6 * n + 0.5))
    noise = {k for k, v in counter.items() if n >= 3 and v >= threshold}

    cleaned = []
    for lines in pages_lines:
        kept = [l for l in lines if not l or (_norm(l) not in noise and not PAGE_NUM_RE.match(l))]
        out: List[str] = []
        for l in kept:
            if not l:
                if out and out[-1] != "":
                    out.append("")
                continue
            prev = out[-1] if out else ""
            if prev and not BULLET_RE.match(l):
                if re.search(r"[A-Za-z]-$", prev) and l[:1].islower():      # de-hyphenate
                    out[-1] = prev[:-1] + l
                    continue
                if len(prev) >= 60 and not re.search(r"[.:;!?]$", prev):    # wrapped line
                    out[-1] = prev + " " + l
                    continue
            out.append(l)
        cleaned.append("\n".join(out).strip())
    return cleaned


def build_chunks(pages: List[str]) -> List[Dict]:
    """Sentence/paragraph-aware character chunking that keeps page metadata.
    A chunk that spans pages stores every page it meaningfully overlaps."""
    full, spans = "", []
    for i, text in enumerate(pages, start=1):
        if not text.strip():
            continue
        if full:
            full += "\n\n"
        spans.append((len(full), len(full) + len(text), i))
        full += text
    page_ends = [e for _, e, _ in spans[:-1]]
    chunks, pos, L = [], 0, len(full)
    while pos < L:
        end, page_cut = min(pos + CHUNK_SIZE, L), False
        if end < L:
            # Prefer ending a chunk at a page boundary so source pages stay precise.
            b = [e for e in page_ends if pos + CHUNK_SIZE * 0.35 < e <= end]
            if b:
                end, page_cut = max(b), True
            else:
                window = full[pos:end]
                cut = max(window.rfind("\n\n"), window.rfind(". "), window.rfind("\n"))
                if cut > CHUNK_SIZE * 0.5:
                    end = pos + cut + 1
        piece = full[pos:end].strip()
        if piece:
            ov = {p: min(e, end) - max(s, pos) for s, e, p in spans if s < end and e > pos}
            pgs = sorted(p for p, o in ov.items() if o >= 50) or [max(ov, key=ov.get)]
            chunks.append({"text": piece, "page": pgs[0], "pages": pgs})
        if end >= L:
            break
        if page_cut:
            pos = end + 2                      # no overlap across a page boundary
            continue
        nxt = end - CHUNK_OVERLAP
        sp = full.find(" ", nxt, nxt + 40)
        pos = max(sp + 1 if sp != -1 else nxt, pos + 1)
    return chunks


# ------------------------------------------------------------------ session / vector store
chroma = chromadb.EphemeralClient(settings=Settings(anonymized_telemetry=False))
lock = threading.Lock()


def new_history() -> List[Dict[str, str]]:
    return [{"role": "system", "content": SYSTEM_PROMPT}]


state = {"filename": None, "pages": 0, "chunks": 0, "collection": None, "history": new_history()}


def drop_collection():
    if state["collection"]:
        try:
            chroma.delete_collection(state["collection"])
        except Exception:
            pass


def reset_state():
    drop_collection()
    state.update(filename=None, pages=0, chunks=0, collection=None, history=new_history())


def validate_history(history):
    assert history and history[0]["role"] == "system", "System prompt must be first"
    for m in history:
        assert set(m) == {"role", "content"} and m["role"] in {"system", "user", "assistant"}


def retrieve(query: str, k: int = TOP_K) -> List[Dict]:
    col = chroma.get_collection(state["collection"])
    res = col.query(query_embeddings=embed([query]), n_results=min(k, col.count()),
                    include=["documents", "metadatas", "distances"])
    return [{"text": d, "pages": [int(x) for x in m["pages"].split(",")],
             "distance": round(float(dist), 4)}
            for d, m, dist in zip(res["documents"][0], res["metadatas"][0], res["distances"][0])]


def extract_sources(answer: str, hits: List[Dict]) -> List[int]:
    """Pages cited by the LLM in its 'Source(s): Page(s) ...' line, limited to retrieved pages."""
    allowed = {p for h in hits for p in h["pages"]}
    found = re.findall(r"Sources?:\s*Pages?\s*([0-9][0-9,\s&and\-]*)", answer, flags=re.I)
    pages = {int(x) for f in found for x in re.findall(r"\d+", f)}
    return sorted(pages & allowed)


def call_groq(messages: List[Dict[str, str]]) -> str:
    key = os.getenv("GROQ_API_KEY", "")
    if not key or "your_groq" in key:
        raise HTTPException(500, "GROQ_API_KEY is not configured. Copy .env.example to .env and set it.")
    from groq import Groq
    try:
        resp = Groq(api_key=key).chat.completions.create(
            model=GROQ_MODEL, messages=messages, temperature=0.1, max_tokens=700)
        return (resp.choices[0].message.content or "").strip()
    except Exception as exc:
        raise HTTPException(502, f"LLM request failed: {type(exc).__name__}: {exc}")


# ------------------------------------------------------------------ app
@asynccontextmanager
async def lifespan(app: FastAPI):
    threading.Thread(target=lambda: embed(["warm up"]), daemon=True).start()
    yield


app = FastAPI(title=APP_TITLE, lifespan=lifespan)
app.mount("/static", StaticFiles(directory=BASE_DIR / "static"), name="static")
templates = Jinja2Templates(directory=BASE_DIR / "templates")


class ChatRequest(BaseModel):
    message: str


@app.get("/", response_class=HTMLResponse)
def index(request: Request):
    return templates.TemplateResponse(request, "index.html", {
        "title": APP_TITLE, "subtitle": APP_SUBTITLE, "examples": EXAMPLES})


@app.get("/status")
def status():
    return {k: state[k] for k in ("filename", "pages", "chunks")} | {
        "ready": state["collection"] is not None,
        "history": [m for m in state["history"] if m["role"] != "system"]}


@app.post("/upload")
def upload(file: UploadFile = File(...)):
    name = file.filename or ""
    if not name.lower().endswith(".pdf") or (file.content_type or "application/pdf") not in (
            "application/pdf", "application/x-pdf", "application/octet-stream"):
        raise HTTPException(400, "Unsupported file type. Only PDF (.pdf) files are accepted.")
    data = file.file.read()
    if not data:
        raise HTTPException(400, "The uploaded file is empty.")
    if len(data) > MAX_PDF_BYTES:
        raise HTTPException(413, "The PDF is too large (limit 20 MB).")
    if b"%PDF-" not in data[:1024]:
        raise HTTPException(400, "The file is not a valid PDF (bad header).")

    raw = extract_pages(data)
    cleaned = clean_pages(raw)
    if not any(p.strip() for p in cleaned):
        raise HTTPException(422, "No extractable text found (scanned/image-only or empty PDF).")
    chunks = build_chunks(cleaned)

    embeddings = embed([c["text"] for c in chunks])
    with lock:
        reset_state()
        name_ = f"{SLUG}_{uuid.uuid4().hex[:8]}"
        col = chroma.create_collection(name_, metadata={"hnsw:space": "cosine"})
        col.add(ids=[f"c{i}" for i in range(len(chunks))],
                documents=[c["text"] for c in chunks], embeddings=embeddings,
                metadatas=[{"page": c["page"], "pages": ",".join(map(str, c["pages"]))} for c in chunks])
        state.update(filename=name, pages=len(raw), chunks=len(chunks), collection=name_)
    return {"message": "PDF uploaded and indexed successfully.", "filename": name,
            "pages": len(raw), "chunks": len(chunks)}


@app.post("/chat")
def chat(req: ChatRequest):
    query = (req.message or "").strip()
    if not query:
        raise HTTPException(400, "Please enter a question.")
    if len(query) > MAX_QUERY_CHARS:
        raise HTTPException(400, f"Question too long (max {MAX_QUERY_CHARS} characters).")
    with lock:
        if not state["collection"]:
            raise HTTPException(400, "No document indexed yet. Please upload a PDF first.")
        history = state["history"]
        # Short follow-ups ("and its price?") are enriched with the previous question for retrieval.
        prev_users = [m["content"] for m in history if m["role"] == "user"]
        retrieval_query = query if len(query.split()) >= 6 or not prev_users else prev_users[-1] + " " + query
        hits = retrieve(retrieval_query)

        context = "\n\n".join(f"[Chunk {i} | Source: Page(s) {', '.join(map(str, h['pages']))}]\n{h['text']}"
                              for i, h in enumerate(hits, 1))
        grounded_turn = f"Retrieved document context:\n{context}\n\nUser question: {query}"
        window = history[1:][-MAX_HISTORY_TURNS * 2:]
        messages = [history[0]] + window + [{"role": "user", "content": grounded_turn}]
        validate_history(messages)

        answer = call_groq(messages)
        history.append({"role": "user", "content": query})
        history.append({"role": "assistant", "content": answer})
        validate_history(history)

    sources = extract_sources(answer, hits)
    answer_text = re.sub(r"\n*\s*Sources?:\s*Pages?\s*[0-9][0-9,\s&and\-]*\s*$", "", answer, flags=re.I).strip()
    return {"answer": answer, "answer_text": answer_text, "sources": sources,
            "retrieved": [{"pages": h["pages"], "distance": h["distance"],
                           "preview": h["text"][:140]} for h in hits],
            "turns": (len(history) - 1) // 2}


@app.post("/chat/reset")
def chat_reset():
    with lock:
        reset_state()
    return {"message": "Session reset. Upload a new PDF to start a fresh conversation."}
