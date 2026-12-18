"""
Finding the chunks that are most relevant to a question.

  1. Narrow down by metadata: file name, company, scope, year.
  2. Rank what is left in up to three ways:
       - BM25 keyword search          (good at exact terms like "finance costs")
       - BM25 on table chunks only    (financial answers usually live in tables)
       - vector similarity            (good at meaning: "debt" vs "borrowings")
  3. Merge the rankings with Reciprocal Rank Fusion and keep the top few.
"""
import math
import re
from collections import Counter, defaultdict

import numpy as np

from . import config, store
from .chunking import is_table_row


def tokens(text):
    return re.findall(r"[a-z0-9]+", text.lower())


# Words that appear in many company names, so they don't identify a company.
# "Waaree" identifies one; "Energies" or "Limited" does not.
GENERIC_NAME_WORDS = {
    "limited", "ltd", "plc", "inc", "private", "pvt", "energy", "energies", "power", "corporation",
    "corp", "global", "the", "and", "company", "india", "industries", "group", "llc",
}


def years_in(query):
    """Financial years mentioned in a question: FY18, FY 2017-18, 2021 ..."""
    years = set()

    # "FY18", "FY 2018", "FY 2017-18" (for a range, the second year is the financial year)
    for match in re.finditer(r"\bFY\s*'?(\d{2,4})(?:\s*[-–/]\s*(\d{2,4}))?", query, re.I):
        year = int(match.group(2) or match.group(1))
        years.add(year if year > 100 else 2000 + year)

    # "2017-18" without the FY
    for match in re.finditer(r"\b(20\d\d)\s*[-–/]\s*(\d{2})\b", query):
        years.add(2000 + int(match.group(2)))

    # a plain year like "2021" (after removing the ranges handled above)
    rest = re.sub(r"\b20\d\d\s*[-–/]\s*\d{2}\b", "", query)
    years.update(int(y) for y in re.findall(r"(?<![\d'])(20\d\d)\b", rest))

    return sorted(years)

# Words in a question that mean "look at the scanned or image documents".
OCR_WORDS = {"scanned", "scan", "ocr", "image", "screenshot", "png", "jpg", "jpeg"}


class Retriever:
    def __init__(self, index_dir, embed_query):
        self.embed_query = embed_query  # a function: question -> vector
        self.chunks = store.load_chunks(index_dir)
        self.companies = sorted({c["company"] for c in self.chunks} - {"unknown"})
        self.files = sorted({c["source_document"] for c in self.chunks})

        # Vectors, lined up with the chunks. Not every chunk has one yet,
        # so has_vec remembers which rows are real.
        saved = store.load_vectors(index_dir, config.EMBED_MODEL, config.EMBED_DIM)
        self.vecs = np.zeros((len(self.chunks), config.EMBED_DIM), np.float32)
        self.has_vec = np.zeros(len(self.chunks), bool)
        for i, chunk in enumerate(self.chunks):
            vector = saved.get(store.chunk_id(chunk))
            if vector is not None:
                self.vecs[i] = vector
                self.has_vec[i] = True

        # A chunk counts as a table if it has at least 8 table rows.
        self.tabular = np.array(
            [sum(is_table_row(line) for line in c["text"].split("\n")) >= 8 for c in self.chunks], bool
        )

        # For BM25 we build an inverted index: word -> [(chunk number, times it appears)].
        self.postings = defaultdict(list)
        self.lengths = np.zeros(len(self.chunks))
        for i, chunk in enumerate(self.chunks):
            counts = Counter(tokens(chunk["statement_scope"] + " " + chunk["text"]))
            self.lengths[i] = sum(counts.values())
            for word, count in counts.items():
                self.postings[word].append((i, count))
        self.average_length = self.lengths.mean() or 1

    def catalog(self):
        """One line per file, so the LLM can answer "what is file X about?"."""
        lines = {}
        for c in self.chunks:
            lines.setdefault(c["source_document"],
                             f"{c['source_document']}: {c['company']}, report year {c['fiscal_year']}")
        return "\n".join(lines.values())

    def bm25(self, query, k1=1.5, b=0.75):
        """
        Standard BM25 score of every chunk for this query.
        A word scores more if it is rare overall (idf) and frequent in the chunk (tf),
        with a correction so long chunks don't win just for being long.
        k1 and b are the usual default values.
        """
        scores = np.zeros(len(self.chunks))
        total = len(self.chunks)
        for word in set(tokens(query)):
            matches = self.postings.get(word)
            if not matches:
                continue
            idf = math.log(1 + (total - len(matches) + 0.5) / (len(matches) + 0.5))
            ids, tf = np.array(matches).T
            length_penalty = 1 - b + b * self.lengths[ids] / self.average_length
            scores[ids] += idf * tf * (k1 + 1) / (tf + k1 * length_penalty)
        return scores

    def _mask(self, query, year):
        """
        Decide which chunks are allowed for this question (True = allowed).

        The filters are "soft": if a filter would leave nothing at all, it is
        skipped. A wrong guess should never make the answer impossible to find.
        """
        mask = np.ones(len(self.chunks), bool)

        def narrow(keep):
            nonlocal mask
            narrowed = mask & np.array([keep(c) for c in self.chunks], bool)
            if narrowed.any():
                mask = narrowed

        lowered = query.lower()

        # File name mentioned in the question. If one matching name is contained in
        # another ("a.pdf" inside "scan_a.pdf"), keep only the longer one.
        named_files = {f for f in self.files if f.lower() in lowered}
        named_files = {f for f in named_files
                       if not any(f != g and f.lower() in g.lower() for g in named_files)}
        if named_files:
            narrow(lambda c: c["source_document"] in named_files)

        query_words = set(tokens(query))

        # The question says it is about a scanned document or an image: look at
        # the OCR'd pages first. Without this, a text PDF that prints the same
        # statement can outrank the scanned copy and the OCR path is never used.
        if query_words & OCR_WORDS:
            narrow(lambda c: c["document_type"] == "ocr")

        # Company mentioned in the question.
        named = {name for name in self.companies if (set(tokens(name)) - GENERIC_NAME_WORDS) & query_words}
        if named:
            narrow(lambda c: c["company"] in named or c["company"] == "unknown")

        # "standalone" or "consolidated" mentioned in the question.
        for scope in ("standalone", "consolidated"):
            if scope in lowered:
                narrow(lambda c: c["statement_scope"] in (scope, "unknown"))

        if year:
            available = {c["fiscal_year"] for i, c in enumerate(self.chunks) if mask[i]}
            # Use that year's own report. If we don't have it, use the next year's
            # report, because it prints the previous year's figures for comparison.
            if year in available:
                chosen = year
            elif year + 1 in available:
                chosen = year + 1
            else:
                chosen = None
            if chosen:
                narrow(lambda c: c["fiscal_year"] in (chosen, "unknown"))

        return mask

    def _search_one(self, query, query_vector, year, k):
        mask = self._mask(query, year)

        # A score of -infinity means "not allowed in this ranking".
        keyword = self.bm25(query)
        rankings = [
            np.where(mask, keyword, -np.inf),
            np.where(mask & self.tabular, keyword, -np.inf),
        ]
        if query_vector is not None:
            similarity = self.vecs @ query_vector  # cosine similarity, vectors are unit length
            rankings.append(np.where(mask & self.has_vec, similarity, -np.inf))

        # Reciprocal Rank Fusion. BM25 scores and cosine similarities are on different
        # scales and can't be added, so we use only the *position* in each ranking:
        # a chunk gets 1 / (60 + position) from every list it appears in.
        fused = defaultdict(float)
        for scores in rankings:
            best_first = np.argsort(-scores)[:config.CANDIDATES]
            for position, i in enumerate(best_first, start=1):
                if np.isfinite(scores[i]):
                    fused[int(i)] += 1 / (config.RRF_K + position)

        return sorted(fused, key=fused.get, reverse=True)[:k]

    def search(self, query, k=None):
        k = k or config.TOP_K

        query_vector = None
        if self.has_vec.any():
            try:
                query_vector = self.embed_query(query)
            except Exception as error:
                # Quota or network problem. Keyword search still works, so carry on.
                print(f"[retrieve] query embedding failed, using BM25 only: {type(error).__name__}: {error}")

        years = years_in(query) or [None]
        per_year = max(4, k // len(years)) if len(years) > 1 else k

        # Search once per year. Otherwise in "compare FY20 and FY21" one year
        # could take all the slots and the other would never reach the LLM.
        found = []
        for year in years:
            for i in self._search_one(query, query_vector, year, per_year):
                if i not in found:
                    found.append(i)
        return [self.chunks[i] for i in found]
