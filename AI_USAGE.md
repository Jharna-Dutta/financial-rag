# AI Usage Declaration

## Tools used
- **Claude (Anthropic)** for planning, code generation, testing and documentation.
- **Google Gemini API** at runtime, as the embedding model and the answer-generation LLM of the chatbot itself.

## Extent of use
Most of the code and the first draft of this documentation were written by Claude, working from my prompts, the assignment brief and the provided PDFs. I drafted the initial architecture plan, reviewed the approach, set the requirement that the system must not depend on the sample files, ran the pipeline in Google Colab with my own API key, tested the answers, and handled deployment.

## Methodology and prompts
1. **Understand the brief.** Shared the assignment document and one annual report. Prompt: "this is an assignment. with an example of a pdf. how to proceed before going to vercel".
2. **Inspect the real data first.** Gave access to all 14 PDFs, so that page counts, units, scanned pages and layout problems were known before writing code.
3. **Plan, then critique the plan.** Wrote a 14-step workflow (selective OCR, table-aware chunking, hybrid retrieval, one LLM call per answer, evaluation) and asked: "how is this approach". The review changed the embedding choice, added company/year/unit/scope metadata and cut lower-priority components.
4. **Require generalisation.** Prompted that these PDFs are only examples and the system should not depend on them. This led to detection-based metadata, soft filters and no file-specific logic.
5. **Prototype in Colab.** Prompt: "build it so that i can run it first in colab". Ingested a report, tested retrieval, OCR, sourced answers and follow-up questions against figures checked in the PDF.
6. **Debug from real output.** Pasted errors and outputs back, which led to a request timeout, a change of default model, and handling of the free-tier embedding quota (resumable embedding, BM25 fallback).
7. **Productionise.** Converted the prototype into the FastAPI app, ingestion CLI and Vercel deployment in this repository.
