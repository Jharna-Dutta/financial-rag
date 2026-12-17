"""
The ingestion script. Run on my machine (or Colab), not on Vercel.

  python ingest.py --input ./data                    # read the files, chunk them, embed them
  python ingest.py --input ./data --no-embed         # read and chunk only
  python ingest.py --embed-only                      # embed whatever is not embedded yet
  python ingest.py --embed-only --files a.pdf b.pdf  # embed only these files
"""
import argparse
import os
import time
from pathlib import Path

from rag import config, store
from rag.chunking import context_header


def build_chunks(folder, index_dir):
    # Imported here, not at the top: --embed-only doesn't need the PDF and OCR libraries.
    from rag import chunking, extract, metadata

    files = sorted(f for f in Path(folder).rglob("*") if f.suffix.lower() in extract.SUPPORTED)
    if not files:
        raise SystemExit(f"No PDF/PNG/JPEG files found in {folder}")

    all_chunks = []
    for file in files:
        try:
            pages = list(extract.extract_file(file))
            company = metadata.detect_company(pages)
            year = metadata.detect_fiscal_year(pages, file.name)
            chunks = chunking.make_chunks(pages, company, year)
        except Exception as error:
            # One unreadable file should not stop the other files.
            print(f"! skipped {file.name}: {type(error).__name__}: {error}")
            continue

        ocr_pages = sum(p["document_type"] == "ocr" for p in pages)
        print(f"{file.name}: {company} | FY {year} | {len(pages)} pages ({ocr_pages} via OCR) | {len(chunks)} chunks",
              flush=True)
        all_chunks += chunks

    if not all_chunks:
        raise SystemExit("No text could be extracted.")
    store.save_chunks(all_chunks, index_dir)
    print(f"Saved {len(all_chunks)} chunks")


def embed_with_retry(chunk):
    from rag import llm

    attempts = 6
    for attempt in range(attempts):
        try:
            return llm.embed(context_header(chunk) + "\n" + chunk["text"])
        except Exception as error:
            # A per-minute limit goes away if we wait. A per-day limit doesn't, so give up.
            if "PerDay" in str(error) or attempt == attempts - 1:
                raise
            wait = 15 * (attempt + 1)
            print(f"  {type(error).__name__}, retrying in {wait}s", flush=True)
            time.sleep(wait)


def embed_chunks(index_dir, only=None, pause=0.65):
    chunks = store.load_chunks(index_dir)
    if only:
        # Keep only the requested files, in the order they were given.
        order = {name: position for position, name in enumerate(only)}
        chunks = [c for c in chunks if c["source_document"] in order]
        chunks.sort(key=lambda c: order[c["source_document"]])

    # Skip everything embedded in an earlier run. This is what makes it resumable.
    vectors = store.load_vectors(index_dir, config.EMBED_MODEL, config.EMBED_DIM)
    todo = [c for c in chunks if store.chunk_id(c) not in vectors]
    print(f"{len(chunks) - len(todo)} chunks already embedded, {len(todo)} to go ({config.EMBED_MODEL})", flush=True)

    done = 0
    try:
        for chunk in todo:
            vectors[store.chunk_id(chunk)] = embed_with_retry(chunk)
            done += 1
            if done % 25 == 0:
                store.save_vectors(vectors, index_dir, config.EMBED_MODEL)
                print(f"  {done}/{len(todo)}", flush=True)
            time.sleep(pause)  # small gap between calls, to stay under the per-minute limit
    except (Exception, KeyboardInterrupt) as error:
        print(f"\nStopped: {type(error).__name__}: {str(error)[:400]}\n"
              "Progress is saved. Run the same command again to resume.")
    finally:
        if vectors:
            store.save_vectors(vectors, index_dir, config.EMBED_MODEL)
    print(f"Embedded {done} chunks in this run")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--input", help="folder containing PDF / PNG / JPEG files")
    parser.add_argument("--no-embed", action="store_true")
    parser.add_argument("--embed-only", action="store_true")
    parser.add_argument("--files", nargs="*", help="embed only these file names, in this order")
    args = parser.parse_args()

    index_dir = config.INDEX_DIR
    index_dir.mkdir(exist_ok=True)

    if not args.embed_only:
        if not args.input:
            parser.error("--input is required unless --embed-only is used")
        build_chunks(args.input, index_dir)

    if not args.no_embed:
        if not os.environ.get("GEMINI_API_KEY"):
            raise SystemExit("Set GEMINI_API_KEY first (or pass --no-embed).")
        embed_chunks(index_dir, args.files)


if __name__ == "__main__":
    main()
