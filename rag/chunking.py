"""
Step 3 of ingestion: split each page into chunks.

Two rules:
  1. Split only between lines, so a table row is never cut in half.
  2. If a table continues into a second chunk, repeat the lines above it (title,
     unit, column headers). A row of numbers is useless without "FY18 | FY17".
"""
import re

from . import config
from .metadata import detect_scope, detect_unit

NUMBER = re.compile(r"\(?-?\d[\d,]*(?:\.\d+)?\)?")


def is_table_row(line):
    # "|" marks a column gap (added during extraction). Two or more numbers = data row.
    return "|" in line and len(NUMBER.findall(line)) >= 2


def split_long_lines(text):
    """A single line longer than a whole chunk has to be cut."""
    size = config.CHUNK_CHARS
    lines = []
    for line in text.split("\n"):
        pieces = [line[i:i + size] for i in range(0, len(line), size)]
        lines += pieces or [""]
    return lines


def find_table_header(lines):
    """The (up to 10) lines just above the first table row on the page."""
    for position, line in enumerate(lines):
        if is_table_row(line):
            header = lines[max(0, position - 10):position]
            # Keep the header small, or it would eat up the chunk.
            while header and len("\n".join(header)) > config.CHUNK_CHARS // 4:
                header.pop(0)
            return header
    return []


def split_page(text):
    lines = split_long_lines(text)
    header = find_table_header(lines)

    chunks = []
    current = []   # lines of the chunk being built
    size = 0       # its length in characters
    new_lines = 0  # how many of its lines are new (not header or overlap)

    for line in lines:
        if new_lines and size + len(line) > config.CHUNK_CHARS:
            # This chunk is full. Save it and start the next one with the
            # table header plus the last few lines, so context carries over.
            chunks.append("\n".join(current))
            overlap = current[-config.OVERLAP_LINES:]
            if len("\n".join(overlap)) > config.CHUNK_CHARS // 4:
                overlap = []
            current = header + overlap
            size = sum(len(x) + 1 for x in current)
            new_lines = 0

        current.append(line)
        size += len(line) + 1
        new_lines += 1

    if new_lines:
        chunks.append("\n".join(current))

    # Drop fragments too short to mean anything (a lone page number, for instance).
    return [chunk for chunk in chunks if len(chunk.strip()) > 40]


def make_chunks(pages, company, fiscal_year):
    chunks = []
    scope = "unknown"
    for page in pages:
        # "Consolidated" is usually printed where that section starts, so a page
        # without a heading keeps the scope of the pages before it.
        scope = detect_scope(page["text"]) or scope
        unit = detect_unit(page["text"])

        for text in split_page(page["text"]):
            chunks.append({
                "source_document": page["source_document"],
                "page_number": page["page_number"],
                "document_type": page["document_type"],
                "company": company,
                "fiscal_year": fiscal_year,
                "statement_scope": scope,
                "unit": unit,
                "text": text,
            })
    return chunks


def context_header(chunk):
    """One line describing where a chunk comes from. It is embedded with the chunk and shown to the LLM."""
    year = chunk["fiscal_year"]
    year = f"FY{year}" if year != "unknown" else "unknown"
    return (f"[company: {chunk['company']} | report year: {year} | scope: {chunk['statement_scope']} | "
            f"unit: {chunk['unit']} | file: {chunk['source_document']} | page: {chunk['page_number']}]")
