"""
The web app. Three routes:
  GET  /            the chat page
  GET  /api/health  what is indexed (useful to check a deployment)
  POST /api/chat    takes a question, returns the answer and its sources

Vercel looks for a variable called `app` in app.py, so no extra config is needed.
"""
from functools import lru_cache
from pathlib import Path

from fastapi import FastAPI
from fastapi.responses import HTMLResponse, JSONResponse
from pydantic import BaseModel, Field

from rag import config, llm
from rag.generate import answer
from rag.retrieve import Retriever

app = FastAPI(title="Financial Document RAG")
PAGE = (Path(__file__).resolve().parent / "static" / "index.html").read_text(encoding="utf-8")


# Loading the index takes a couple of seconds, so do it once and reuse it.
@lru_cache(maxsize=1)
def get_retriever():
    return Retriever(config.INDEX_DIR, lambda question: llm.embed(question, is_query=True))


# Pydantic validates the request body. Bad input is rejected before our code runs.
class Message(BaseModel):
    role: str
    content: str = Field(max_length=8000)


class ChatRequest(BaseModel):
    question: str = Field(min_length=1, max_length=2000)
    history: list[Message] = Field(default=[], max_length=20)


def error_response(message, status):
    return JSONResponse({"error": message}, status_code=status)


@app.get("/", response_class=HTMLResponse)
def home():
    return PAGE


@app.get("/api/health")
def health():
    retriever = get_retriever()
    return {
        "files": retriever.files,
        "chunks": len(retriever.chunks),
        "chunks_with_embeddings": int(retriever.has_vec.sum()),
        "embedding_model": config.EMBED_MODEL,
    }


# The server keeps no conversation state. The browser sends the recent history
# with every question, which suits serverless functions.
@app.post("/api/chat")
def chat(request: ChatRequest):
    question = request.question.strip()
    if not question:
        return error_response("Please type a question.", 400)

    history = [message.model_dump() for message in request.history]
    try:
        return answer(get_retriever(), question, history)
    except FileNotFoundError:
        return error_response("The document index is missing. Run ingest.py first.", 500)
    except Exception as error:
        # Log the real error for us, show the user something readable.
        print(f"[chat] {type(error).__name__}: {error}")
        if "429" in str(error) or "RESOURCE_EXHAUSTED" in str(error):
            return error_response("The free API quota is busy right now. Please try again in a minute.", 429)
        return error_response("The language model did not respond. Please try again.", 502)
