# Financial Document RAG Chatbot

A multi-modal RAG chatbot that answers questions about financial reports and cites the source file and page.

**Live URL:** https://financial-rag-gold.vercel.app

## How it works

```
INGESTION (local, once)                              QUERY (Vercel)
PDF / PNG / JPEG                                     question (+ chat history)
   -> per page: text layer or OCR   extract.py          -> rewrite if it is a follow-up     generate.py
   -> company, FY, unit, scope      metadata.py         -> soft metadata filters            retrieve.py
   -> table-aware chunks            chunking.py         -> vector search + BM25, fused (RRF) retrieve.py
   -> Gemini embeddings             llm.py, ingest.py   -> one grounded LLM call            generate.py
   -> index/ (file-based)           store.py            -> answer + cited file and page     app.py
```

| Part | Choice |
|---|---|
| PDF text | PyMuPDF, with rows rebuilt from word coordinates |
| OCR | Tesseract 5 |
| Embeddings | `gemini-embedding-2`, 768 dimensions (same model for chunks and queries) |
| Vector store | File-based index deployed with the app (`index/`) |
| Keyword search | BM25, implemented in `rag/retrieve.py` |
| LLM | `gemini-3.5-flash-lite`, falling back to `gemini-3.8-flash` |
| API and UI | FastAPI + one static HTML page, deployed on Vercel |

## Design decisions and challenges

- **OCR only where needed.** A page goes to Tesseract if it has under 100 characters of text and images cover at least 30% of it. PNG/JPEG files always go to OCR.
- **Table rows break in naive extraction.** Some PDFs store text out of visual order, so rows are rebuilt from word coordinates to keep each label next to its values. When a long table is split, the title, unit and column headers are repeated in the next chunk.
- **Two-page spreads.** Some reports put two printed pages on one PDF page. These are detected from the empty centre gutter and split before extraction.
- **Units differ across reports** (lakhs, crore, million, sometimes within one company). The detected unit is stored per page and passed to the LLM, which is told to convert before comparing.
- **Standalone vs consolidated.** Annual reports contain both sets of statements, so the scope is detected and stored as metadata.
- **Filters are soft.** Company, year, scope and file name filters are applied only if they leave candidates, so a failed metadata detection cannot hide a document. Multi-year questions get retrieval slots for each year.
- **Nothing is hardcoded to the sample files.** Company names and years are detected from the documents at ingestion time.
- **Free-tier limits.** Embedding is resumable. If a chunk has no embedding yet, or the embedding API is unavailable at query time, retrieval continues with BM25.
- **Citations.** The UI shows only the pages the answer cites, not everything that was retrieved. Page numbers are PDF page numbers, which can differ from the printed ones.

## Current index and known limitations

- 14 annual/quarterly reports (Adani Green FY18-FY25 and Q4 FY25, ReNew FY22-FY24, Waaree FY23-FY24) plus one image-only test PDF: 6,455 chunks in total.
- **Embeddings are generated for a subset of the chunks** because of the Gemini free-tier daily request limit. All chunks are searchable with BM25; vector search covers the embedded ones. `GET /api/health` reports the current count, and `python ingest.py --embed-only` embeds the rest.
- Charts are not interpreted visually; only their text is indexed.
- Metadata detection is heuristic and tuned for English-language reports.
- Future work: a cross-encoder reranker, vision descriptions for charts, and a hosted vector database for larger corpora.

## Run locally

Requires Python 3.12+ and [Tesseract](https://tesseract-ocr.github.io/tessdoc/Installation.html).

```bash
python -m venv .venv
source .venv/bin/activate                 # Windows: .venv\Scripts\activate
pip install -r requirements-ingest.txt

export GEMINI_API_KEY=your_key            # PowerShell: $env:GEMINI_API_KEY="your_key"

# 1. Build the index from any folder of PDF / PNG / JPEG files (skip to use the included index)
python ingest.py --input ./data

# 2. Or only add embeddings to the existing index (resumable)
python ingest.py --embed-only

# 3. Start the chatbot at http://localhost:8000
uvicorn app:app --reload
```

## Deploy to Vercel

1. Push this folder to a GitHub repository, including `index/`.
2. On https://vercel.com/new import the repository. FastAPI is detected from `app.py`; no build settings are needed.
3. Under **Environment Variables** add `GEMINI_API_KEY`.
4. Deploy. Check `https://<your-app>.vercel.app/api/health`, then open the root URL.

| Environment variable | Required | Default |
|---|---|---|
| `GEMINI_API_KEY` | yes | |
| `LLM_MODELS` | no | `gemini-3.5-flash-lite,gemini-3.8-flash` |
| `EMBED_MODEL` | no | `gemini-embedding-2` |
| `TOP_K` | no | `8` |

OCR and PDF libraries are needed only for ingestion, so they are not installed on Vercel.

## Sample questions

The assignment's sample questions use placeholder companies (Innovate Inc., Global Corp, Company X) that are not in the provided dataset. These are the equivalent questions on the provided documents, with expected answers verified against the PDFs.

| Tests | Question | Answer | Source |
|---|---|---|---|
| Text-based PDF extraction | What was Adani Green's standalone net loss for FY 2017-18? | ₹2,861.39 lakhs | `agel_FY18.pdf`, p. 34 and 59 |
| OCR pipeline | What were the total liabilities in scanned_balance_sheet_agel_FY18.pdf? | ₹10,82,256.18 lakhs as at 31 March 2018 (consolidated) | `samples/scanned_balance_sheet_agel_FY18.pdf`, p. 1 (image-only PDF) |
| Retrieval across documents | Compare Adani Green's consolidated net cash from operating activities in FY20 and FY21. | FY20: ₹1,96,513.74 lakhs (₹1,965.14 crore). FY21: ₹1,601 crore. A fall of about 18.5%. | `agel_FY20.pdf`, p. 102; `agel_FY21.pdf`, p. 299 |
| Metadata retrieval | What company is agel_FY18.pdf about? | Adani Green Energy Limited | `agel_FY18.pdf` |
