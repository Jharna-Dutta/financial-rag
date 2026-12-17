"""
Turning retrieved chunks into an answer.

  1. If it is a follow-up ("what about last year?"), rewrite it as a full question.
  2. Retrieve chunks for that question.
  3. Give the chunks to the LLM and ask it to answer only from them.
  4. Read the citations out of the answer, to show those pages as sources.
"""
import re

from . import llm
from .chunking import context_header

SYSTEM = """You answer questions about financial reports using ONLY the evidence provided.
Rules:
- If the evidence does not contain the answer, say you could not find it in the documents. Never guess.
- State the unit (lakhs, crore, million, currency) and the period for every figure.
- Say whether a figure is consolidated or standalone. If both exist and the user did not specify, lead with consolidated and say so.
- Tables list several periods side by side. Check the column headers before picking a number.
- When comparing figures in different units, convert first and show the conversion (1 crore = 100 lakhs = 10 million).
- Cite every figure as [file, p. N], one bracket per page, using the file and page from the evidence header.
- A list of the indexed files is provided for questions about which document is about what."""

REWRITE_INSTRUCTIONS = (
    "Rewrite the follow-up as one standalone search question, resolving company, metric and period "
    "from the conversation. If it is already standalone, return it unchanged. Output only the question."
)


def rewrite(question, history):
    # "What about the previous year?" means nothing to a search engine on its own.
    # With no history there is nothing to resolve, so we skip the extra LLM call.
    if not history:
        return question

    recent = history[-6:]
    conversation = "\n".join(f"{m.get('role')}: {str(m.get('content', ''))[:600]}" for m in recent)
    try:
        return llm.generate(f"Conversation:\n{conversation}\n\nFollow-up: {question}", REWRITE_INSTRUCTIONS)
    except Exception:
        return question  # if rewriting fails, searching with the original is better than failing


def cited_sources(answer_text, hits):
    """
    From the retrieved chunks, keep only the pages the answer actually cites.
    Citations look like [agel_FY18.pdf, p. 101].
    """
    cited = set()  # (file name, page number)
    for bracket in re.findall(r"\[([^\[\]]+)\]", answer_text):
        current_file = None
        for part in bracket.split(";"):
            for chunk in hits:
                if chunk["source_document"] in part:
                    current_file = chunk["source_document"]
            if current_file:
                # Remove the file name first, or the 18 in "FY18" would look like a page number.
                without_name = part.replace(current_file, "")
                for number in re.findall(r"\d+", without_name):
                    cited.add((current_file, int(number)))

    # Only accept citations that match a page we really retrieved.
    sources = {}
    for chunk in hits:
        key = (chunk["source_document"], chunk["page_number"])
        if key in cited:
            sources.setdefault(key, {"file": key[0], "page": key[1], "type": chunk["document_type"]})
    return list(sources.values())


def answer(retriever, question, history=None):
    search_query = rewrite(question, history or [])

    hits = retriever.search(search_query)
    if not hits:
        return {"answer": "I could not find anything relevant in the indexed documents.", "sources": []}

    evidence = "\n\n---\n\n".join(context_header(c) + "\n" + c["text"] for c in hits)
    prompt = f"Indexed files:\n{retriever.catalog()}\n\nEvidence:\n{evidence}\n\nQuestion: {search_query}"
    text = llm.generate(prompt, SYSTEM)

    return {"answer": text, "sources": cited_sources(text, hits), "search_query": search_query}
