"""
Everything that talks to the Gemini API is in this file.
There are only two operations: embed a text, and generate a reply.
"""
import os

import numpy as np
from google import genai
from google.genai import types

from . import config

_client = None


def client():
    # Create the client once and reuse it for every request.
    global _client
    if _client is None:
        key = os.environ.get("GEMINI_API_KEY")
        if not key:
            raise RuntimeError("GEMINI_API_KEY is not set")
        options = types.HttpOptions(timeout=config.LLM_TIMEOUT_MS)
        _client = genai.Client(api_key=key, http_options=options)
    return _client


def embed(text, is_query=False):
    """Turn one piece of text into a vector of length 1."""
    settings = {"output_dimensionality": config.EMBED_DIM}

    # Questions and documents are embedded slightly differently for retrieval.
    # gemini-embedding-2 is told which one it is through a prefix in the text,
    # while the older model takes it as a parameter called task_type.
    if config.EMBED_MODEL.startswith("gemini-embedding-2"):
        if is_query:
            text = f"task: question answering | query: {text}"
        else:
            text = f"title: none | text: {text}"
    else:
        settings["task_type"] = "RETRIEVAL_QUERY" if is_query else "RETRIEVAL_DOCUMENT"

    response = client().models.embed_content(
        model=config.EMBED_MODEL,
        contents=text,
        config=types.EmbedContentConfig(**settings),
    )
    vector = np.array(response.embeddings[0].values, dtype=np.float32)

    # Normalise to unit length, so a plain dot product later equals cosine similarity.
    return vector / np.linalg.norm(vector)


def generate(prompt, system):
    """Ask the LLM. Try each configured model in turn until one answers."""
    last_error = None
    for model in config.LLM_MODELS:
        try:
            response = client().models.generate_content(
                model=model,
                contents=prompt,
                config={"system_instruction": system},
            )
            if response.text:
                return response.text.strip()
            last_error = "empty response"
        except Exception as error:
            # Timeout, quota or overload: note it and move on to the next model.
            last_error = f"{type(error).__name__}: {error}"
            print(f"[llm] {model} failed: {last_error}")

    raise RuntimeError(f"All models failed. Last error: {last_error}")
