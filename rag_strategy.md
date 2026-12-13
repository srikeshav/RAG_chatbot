# RAG Strategy Note

## Chunking Strategy
- **Method:** page-aware, recursive character chunking. Cleaned pages are joined into one stream (with per-page character spans); chunks end at a page boundary when one falls in the window, otherwise at a paragraph / sentence / line boundary.
- **Chunk size:** 800 characters (~150-200 tokens). **Overlap:** 150 characters (~19%), not applied across page boundaries.
- **Why:** policy/menu/FAQ facts are short and self-contained, so small chunks give precise retrieval, while overlap keeps facts that straddle a boundary intact. Ending chunks at page boundaries keeps citations precise; a chunk that does span pages (e.g. a very short page) keeps **every** page it overlaps by >= 50 chars (`page` = first page, `pages` = all pages).
- **Cleaning before chunking:** removes repeated headers/footers (short lines recurring on >= 60% of pages, digits normalised), standalone page numbers, extra whitespace, de-hyphenates words and re-joins wrapped lines while preserving bullets/list items.

## Embedding Model
- **Model:** `sentence-transformers/all-MiniLM-L6-v2` (384-d) via the **Sentence-Transformers** library.
- **Why:** free/open-source, runs on CPU, ~80 MB, fast, strong for English semantic search. Embeddings are L2-normalised so cosine similarity is a dot product.

## Vector Database
- **ChromaDB** (in-memory `EphemeralClient`, cosine HNSW index). One collection per uploaded document; deleted on reset or re-upload.
- **Why:** pure-Python, simple API, stores documents + page metadata next to vectors, no server needed.

## Retrieval Strategy
- **Top-k = 5**, cosine similarity (semantic, not keyword) between query and chunk embeddings.
- **Why k = 5:** with 800-char chunks that is ~4,000 characters of context - enough to cover facts spread over 2-3 sections (e.g. a fee plus its waiver rule) while keeping the prompt small and limiting distracting chunks that encourage hallucination.
- Short follow-ups (< 6 words) are combined with the previous user question for retrieval, so "and its price?" still finds the right chunk.
- Source pages shown to the user are the pages the LLM cites in its `Source:` line, validated against the retrieved pages (so refusals, clarifications and off-topic replies show no sources). Retrieved chunks and distances are also returned for transparency.

## Grounding & Conversation
- `rag_prompt.txt` (8 labelled sections) is always the first message. Retrieved context is injected only into the *current* user turn; history stores clean OpenAI-style `{role, content}` messages (last 6 turns sent to Groq), temperature 0.1.
