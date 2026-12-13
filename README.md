# Assignment 2 - RAG Chatbot (FastAPI + ChromaDB + Groq)

## Project Overview
Five PDF-grounded chatbots built on Retrieval-Augmented Generation. The user uploads a PDF, the app indexes it, and every answer is generated **only** from retrieved chunks and shown with its **source page number(s)**. Unsupported questions are refused instead of hallucinated.

## RAG Workflow
Upload PDF -> extract text page-wise (pypdf) -> clean -> chunk (800 chars / 150 overlap) -> attach page metadata -> embed (all-MiniLM-L6-v2) -> store in ChromaDB -> user question -> query embedding -> top-5 retrieval -> RAG prompt + context injection -> Groq LLM -> grounded answer + source pages.

## Implemented Use Cases
| # | Folder | Sample PDF | Port |
|---|--------|-----------|------|
| 1 | `usecase_1_restaurant_rag` | Spice Garden Bistro menu & policies | 8001 |
| 2 | `usecase_2_movie_rag` | StarScreen Cinemas ticket policy & FAQ | 8002 |
| 3 | `usecase_3_it_helpdesk_rag` | Northwind IT support guide | 8003 |
| 4 | `usecase_4_credit_card_rag` | Meridian Platinum card T&C | 8004 |
| 5 | `usecase_5_college_rag` | Lakeview B.Tech CSE handbook | 8005 |

Each folder is self-contained: `main.py`, its own `rag_prompt.txt`, `sample_document.pdf`, `templates/`, `static/`, `test_log.md`.

## Technologies
Python 3.10+, FastAPI, Uvicorn, pypdf, Sentence-Transformers, ChromaDB, Groq Cloud API (`llama-3.3-70b-versatile`), vanilla HTML/CSS/JS.

- **Embedding model:** `sentence-transformers/all-MiniLM-L6-v2`
- **Vector database:** ChromaDB (in-memory, cosine)
- Design details: see `rag_strategy.md`

## Project Structure
```
Assignment2_RAG_Chatbot_<YourName>/
├── README.md  requirements.txt  .env.example  rag_strategy.md
├── generate_test_logs.py   test_cases.json
└── usecase_N_xxx_rag/
    ├── main.py  rag_prompt.txt  sample_document.pdf  test_log.md
    ├── templates/index.html
    └── static/style.css  script.js
```

## Installation
```bash
python -m venv venv
source venv/bin/activate          # Windows: venv\Scripts\activate
pip install -r requirements.txt
```
The embedding model (~80 MB) downloads automatically from Hugging Face on first run (internet needed once).

## Groq API Configuration
1. Get a free key at https://console.groq.com/keys
2. `cp .env.example .env` (Windows: `copy .env.example .env`) and set `GROQ_API_KEY=...`

The key is read from the environment only; it is never in code, HTML or JS. One `.env` in the project root is shared by all use cases.

## Running
```bash
cd usecase_1_restaurant_rag
uvicorn main:app --port 8001
```
Open http://127.0.0.1:8001. Use ports 8001-8005 to run several use cases at once.

## Upload & Test
1. Click **Choose a PDF**, pick that folder's `sample_document.pdf` (or any PDF of that domain), click **Upload & Index**.
2. Ask questions; answers show source page badges and an expandable "Retrieved chunks" panel.
3. **Reset session** clears history, document state and the vector collection.

For every use case test: a normal question, an unavailable fact, an off-topic question and an ambiguous one (the clickable example chips and `test_cases.json` list suitable questions). Example, use case 1: "What is the price of Butter Chicken?", "Do you serve vegan pizza?", "Who won the FIFA World Cup?", "How long do I have?".

## Generating the Test Logs (real outputs)
```bash
python generate_test_logs.py                          # all five
python generate_test_logs.py usecase_1_restaurant_rag
```
Uploads each sample PDF, runs validation checks and the 4 mandatory tests through the real pipeline and Groq, and writes the genuine responses to each `test_log.md`.

## API
`GET /` UI · `GET /status` · `POST /upload` (multipart `file`) · `POST /chat` (`{"message": "..."}`) · `POST /chat/reset`

## Assumptions
- Single-user demo: one active document/conversation per running server (state is in memory).
- Text-based PDFs only (scanned/image PDFs have no extractable text and are rejected with a clear error; no OCR).
- Max PDF size 20 MB, max question length 1000 characters.
