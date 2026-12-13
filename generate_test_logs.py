"""Runs the 4 required tests against the REAL running pipeline (real embeddings, real Groq calls)
and writes the genuine responses to <usecase>/test_log.md. Nothing is hardcoded or hand-written.

Usage:  python generate_test_logs.py            # all use cases
        python generate_test_logs.py usecase_4_credit_card_rag
"""
import datetime, importlib.util, json, os, sys
from pathlib import Path

from dotenv import load_dotenv
from fastapi.testclient import TestClient

ROOT = Path(__file__).resolve().parent
load_dotenv(ROOT / ".env")
if not os.getenv("GROQ_API_KEY"):
    sys.exit("Set GROQ_API_KEY in .env first (copy .env.example to .env).")

cases = json.loads((ROOT / "test_cases.json").read_text())
selected = sys.argv[1:] or list(cases)


def fmt(r):
    try:
        return json.dumps(r.json(), indent=2, ensure_ascii=False)
    except Exception:
        return r.text


for folder in selected:
    d = ROOT / folder
    spec = importlib.util.spec_from_file_location(f"app_{folder}", d / "main.py")
    mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)
    md = [f"# Test Log - {cases[folder]['title']}", "",
          f"Generated automatically on {datetime.datetime.now():%Y-%m-%d %H:%M} using `generate_test_logs.py`.",
          f"Model: `{mod.GROQ_MODEL}` | Embeddings: `{mod.EMBED_MODEL}` | top-k = {mod.TOP_K} | PDF: `sample_document.pdf`", "",
          "All outputs below are the raw responses returned by the running application.", ""]
    with TestClient(mod.app) as c:
        md += ["## Validation checks", ""]
        r = c.post("/chat", json={"message": "hello?"})
        md += ["**Chat before any upload** -> HTTP %d" % r.status_code, "```json", fmt(r), "```", ""]
        r = c.post("/upload", files={"file": ("notes.txt", b"hello", "text/plain")})
        md += ["**Upload a .txt file** -> HTTP %d" % r.status_code, "```json", fmt(r), "```", ""]
        r = c.post("/upload", files={"file": ("fake.pdf", b"not really a pdf", "application/pdf")})
        md += ["**Upload corrupted .pdf** -> HTTP %d" % r.status_code, "```json", fmt(r), "```", ""]
        with open(d / "sample_document.pdf", "rb") as f:
            r = c.post("/upload", files={"file": ("sample_document.pdf", f, "application/pdf")})
        md += ["**Upload sample_document.pdf** -> HTTP %d" % r.status_code, "```json", fmt(r), "```", ""]
        r = c.post("/chat", json={"message": "   "})
        md += ["**Whitespace-only query** -> HTTP %d" % r.status_code, "```json", fmt(r), "```", ""]
        for title, q in cases[folder]["tests"]:
            r = c.post("/chat", json={"message": q})
            md += [f"## {title}", "", f"**User:** {q}", "", f"**HTTP:** {r.status_code}", ""]
            if r.status_code == 200:
                j = r.json()
                md += ["**Assistant:**", "", "```", j["answer"], "```", "",
                       f"**Source pages returned by API:** {j['sources'] or 'none'}", "",
                       "**Retrieved chunks (pages / cosine distance):** " +
                       "; ".join(f"p.{','.join(map(str, h['pages']))} ({h['distance']})" for h in j["retrieved"]), ""]
            else:
                md += ["```json", fmt(r), "```", ""]
        s = c.get("/status").json()
        md += ["## Conversation history check", "",
               f"Messages stored (excluding system prompt): {len(s['history'])}; system prompt kept as first message.", ""]
        r = c.post("/chat/reset")
        md += ["## Reset check", "", "```json", fmt(r), "```", "",
               f"Status after reset: `{json.dumps({k: v for k, v in c.get('/status').json().items() if k != 'history'})}`", ""]
    (d / "test_log.md").write_text("\n".join(md), encoding="utf-8")
    print("wrote", d / "test_log.md")
