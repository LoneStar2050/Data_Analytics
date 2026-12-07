# Task 2 - RAG system design notes

Goal: operators ask questions in plain language about 50+ PDFs (manuals, SOPs, troubleshooting guides) and get a
short answer with the source shown. In this setting a wrong answer is worse than no answer, so most of the design
is about not answering when the documents do not support it.

The diagram is in `architecture_diagram.pptx`. The runnable prototype is in `prototype/`.

## 1. Architecture

**Offline (ingestion)**

1. Parse PDFs with pypdf / PyMuPDF. Scanned pages go through Tesseract OCR. Tables are extracted separately
   (Camelot or pdfplumber) and stored as markdown, because limit tables are exactly what operators ask about.
2. Clean: remove repeated headers and footers, page numbers, table-of-contents pages.
3. Chunk by section (details below) and attach metadata: document, document type (manual / SOP / troubleshooting),
   section title, page, revision date, equipment tag.
4. Embed and write to the vector index. Build a BM25 index over the same chunks.
5. Store a content hash per document so that only changed files are re-processed.

**Online (query)**

1. Input guardrail: sensitive-query filter, optional query rewrite (expand plant abbreviations such as "PH", "ID fan").
2. Hybrid retrieval: dense top 20 + BM25 top 20, merged with reciprocal rank fusion.
3. Rerank the fused list with a cross-encoder, keep the top 4-5.
4. Relevance gate: if the best score is under the threshold, return the fallback message and stop.
5. LLM writes the answer from the numbered chunks only.
6. Output guardrail: grounding check and citation check.
7. Return answer + sources (file, section, page, snippet). Log everything.

## 2. Retrieval strategy

**Chunking.** Split on headings first so a chunk is one procedure or one troubleshooting case. Target 150-250
words; longer sections use a sliding window with about 20% overlap. Numbered steps are never split in the middle
of a step. The section title is prepended to the chunk text before embedding, because a chunk that says "Action:
stop the feed" is useless without knowing which fault it belongs to. I chose small chunks because the questions
are specific ("what does X indicate") and small models like flan-t5 have a short context.
Trade-off: small chunks lose surrounding context. The fix is to retrieve on the small chunk but pass the whole
parent section to the LLM when it fits.

**Embedding model.** `all-MiniLM-L6-v2` in the prototype: 384 dimensions, ~90 MB, fast on CPU. For production I
would move to `BAAI/bge-base-en-v1.5` or `intfloat/e5-base-v2` (768 dimensions, better retrieval quality on
benchmarks, still free). If documents are in Hindi as well as English, `multilingual-e5-base`.

**Retrieval method: hybrid.** Dense search handles paraphrases ("draft not changing" vs "frozen reading"). BM25
handles exact tokens that embeddings blur: tag numbers, error codes, "1375", part numbers. Technical documents
are full of those. RRF is used to merge because it needs no score calibration between the two.

**Relevance and faithfulness.**
- Cross-encoder reranker (`cross-encoder/ms-marco-MiniLM-L-6-v2` or `bge-reranker-base`) on the top 20.
- Metadata filters: if the question names an equipment or says "SOP", filter on that before searching.
- Citations are mandatory: the prompt numbers the chunks and the answer must reference them; the UI always shows
  the source snippet under the answer so the operator can check it.
- Prefer the newest revision when two documents disagree, and say so in the answer.

## 3. Guardrails and failure modes

| Failure | How it is handled |
|---|---|
| Nothing relevant in the corpus | Similarity / reranker score threshold plus keyword coverage check. Below threshold the system says it could not find the answer and suggests who to ask. It does not call the LLM at all |
| Hallucination | (1) prompt restricts to context and offers a NOT FOUND exit, (2) after generation every number and most content words of the answer must appear in the retrieved text, (3) if that fails, return extracted sentences instead of generated text, (4) in production add an NLI model (`cross-encoder/nli-deberta-v3-base`) to check that each answer sentence is entailed by a chunk |
| Sensitive queries | Pattern filter for bypassing interlocks / alarms / trips, credentials, personal data. In production add a small zero-shot classifier and role-based access on documents |
| Prompt injection inside a document | Retrieved text is passed as data only; strip instruction-like lines at ingestion; the output check still applies |
| Outdated or conflicting documents | Revision date in metadata, newest wins, older ones flagged |
| Safety-critical answers | Any answer that touches a safety procedure carries a fixed line telling the operator to follow the signed SOP, and links to it |

**Monitoring.**
- Retrieval: precision@k, recall@k, MRR, nDCG on a labelled set of ~100 real operator questions, re-run on every index or model change.
- Answers: faithfulness (share of answer sentences supported by the context), answer relevance, citation correctness. RAGAS can compute these with a local model.
- Live: no-answer rate, blocked rate, thumbs up/down, p50/p95 latency, questions with low retrieval scores (these show which documents are missing).

## 4. Scalability

**10x documents (500+ PDFs, roughly 50-100k chunks).** Still small for a vector index. Move from `IndexFlatIP` to
FAISS HNSW or IVF, or to a server such as Qdrant / Weaviate, which also gives metadata filtering and persistence.
Ingestion becomes a batch job with incremental updates (content hash). BM25 moves to OpenSearch or the sparse
vectors built into Qdrant.

**100+ concurrent users.** Retrieval is cheap (milliseconds); the LLM is the bottleneck. Run a stateless API
(FastAPI) behind a load balancer; serve the LLM with vLLM or TGI, which batch requests on one GPU; cache embeddings
of frequent questions and cache full answers for repeated questions; stream tokens so the operator sees the
answer start quickly. Operators on shift ask the same things many times, so caching should help a lot.

**Cloud under cost constraints.** Embedding model and reranker on CPU instances with autoscaling. One LLM
option is a quantized 7-8B model (Llama 3.1 8B or Mistral 7B, 4-bit) on a single T4/L4 GPU, scaled to zero
outside shift hours if a cold start of a minute or two is acceptable. The cheaper option is CPU-only with a small
model (flan-t5-large, Phi-3-mini) and extractive answers as the default. Vector DB on a small managed instance or
simply FAISS files on object storage loaded at start-up, which is enough at this size.

## 5. Trade-offs I made in the prototype

- **flan-t5-base instead of a 7B model.** It runs on any laptop and downloads quickly, but it writes short,
  sometimes clipped answers and has a 512-token training context. That is why the pipeline has the extractive
  fallback. With a GPU I would swap in Llama 3.1 8B through Ollama; only the `Generator` class changes.
- **FAISS flat index.** Exact search, no tuning, fine up to ~100k vectors. No persistence layer, the index is
  rebuilt at start (takes seconds for this corpus).
- **No LangChain / LlamaIndex.** The pipeline is about 300 lines, and writing it directly kept every step visible
  and easy to test. For the production version I would use LangChain or LlamaIndex loaders and retrievers rather
  than maintain my own.
- **Word-overlap grounding check instead of NLI.** No extra model to download, but it is weaker (see README).
- **Synthetic sample documents.** They let me write test questions with known answers. The numbers in them are
  made up for the demo and must not be read as real operating limits.
- **Not implemented in the prototype:** reranker, OCR, table extraction, query rewriting, access control, caching.
