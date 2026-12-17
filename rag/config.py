"""
All the settings of the project, in one place.

Each value has a default, and can be changed with an environment variable of
the same name. That way I can change a model on Vercel without editing code.
"""
import os
from pathlib import Path


def setting(name, default):
    # Environment variables are always strings, so convert to the type of the default.
    value = os.environ.get(name, default)
    return type(default)(value)


# The index folder sits next to the rag/ folder.
PROJECT_DIR = Path(__file__).resolve().parents[1]
INDEX_DIR = Path(os.environ.get("INDEX_DIR", PROJECT_DIR / "index"))

# --- Models ---
# Models are tried from left to right. If the first one fails, we use the next.
LLM_MODELS = setting("LLM_MODELS", "gemini-3.5-flash-lite,gemini-3.8-flash").split(",")
LLM_TIMEOUT_MS = setting("LLM_TIMEOUT_MS", 25000)  # don't wait forever for a reply

# Chunks and questions must be embedded with the same model,
# otherwise their vectors are not comparable.
EMBED_MODEL = setting("EMBED_MODEL", "gemini-embedding-2")
EMBED_DIM = setting("EMBED_DIM", 768)

# --- OCR ---
# A page is sent to OCR only if BOTH are true:
# it has very little text, and a good part of it is covered by images.
MIN_TEXT_CHARS = setting("MIN_TEXT_CHARS", 100)
MIN_IMAGE_COVER = setting("MIN_IMAGE_COVER", 0.3)  # 0.3 = 30% of the page
OCR_DPI = setting("OCR_DPI", 250)  # resolution used to render a page for Tesseract

# --- Chunking ---
CHUNK_CHARS = setting("CHUNK_CHARS", 3500)  # maximum size of a chunk, in characters
OVERLAP_LINES = setting("OVERLAP_LINES", 4)  # lines repeated between neighbouring chunks

# --- Retrieval ---
TOP_K = setting("TOP_K", 8)  # chunks given to the LLM
CANDIDATES = setting("CANDIDATES", 40)  # chunks taken from each search before merging
RRF_K = setting("RRF_K", 60)  # standard constant in Reciprocal Rank Fusion
