# RAG prototype

A small question-answering system over the documents in `docs/`. Everything is free and open source and runs
locally on CPU. No API keys.

## Setup

```
python -m venv venv && source venv/bin/activate      # optional
pip install -r requirements.txt
```

Models (downloaded automatically from Hugging Face on first run, about 1.1 GB together):

| Purpose | Model | Size |
|---|---|---|
| Embeddings | `sentence-transformers/all-MiniLM-L6-v2` | ~90 MB |
| Answer generation | `google/flan-t5-base` | ~990 MB |

To use a smaller LLM change `LLM_MODEL` at the top of `rag_prototype.py` to `google/flan-t5-small` (~300 MB).

## Run

```
python rag_prototype.py                                           # interactive
python rag_prototype.py --ask "What does a sudden draft drop indicate?"
python rag_prototype.py --eval                                    # writes evaluation.csv
python rag_prototype.py --mode bm25 --no-llm --ask "..."          # no model download needed
```

Options: `--mode hybrid|dense|bm25` (default hybrid), `--no-llm` (return the best matching sentences instead of
a generated answer), `--docs path` (point it at another folder of `.md`, `.txt` or `.pdf` files).

If the models cannot be loaded (no internet, packages missing) the script prints a warning and falls back to
BM25 retrieval with extractive answers, so it always runs.

## What it does

1. **Ingest**: reads every file in `docs/`, splits on headings so each chunk is one section (long sections get a
   160-word sliding window with 30 words overlap). The section title is kept as metadata and is prepended to the
   text that gets indexed.
2. **Index**: BM25 over keywords, and MiniLM embeddings in a FAISS `IndexFlatIP` (cosine similarity).
3. **Retrieve**: top 20 from each, merged with reciprocal rank fusion, top 4 kept.
4. **Guardrails before answering**:
   - sensitive questions (bypassing interlocks or alarms, passwords, personal data) are refused by a pattern filter;
   - if the best cosine similarity is below 0.30, or less than half of the question's keywords appear in the
     retrieved text, it answers "I could not find this in the documents".
5. **Generate**: flan-t5 gets the question and the numbered chunks and is told to answer only from them or say
   NOT FOUND.
6. **Guardrail after answering**: the answer is kept only if at least 70% of its content words and every number in
   it appear in the retrieved text. Otherwise the system returns the best matching sentences from the chunks instead.
7. **Citations**: every answer prints the source list as `[n] file > section: "snippet"`.

## Sample documents

`docs/` has six short documents (operating manual, start-up SOP, shutdown SOP, two troubleshooting guides,
blockage clearing and safety). **They are synthetic.** I wrote them for this prototype because I wanted a small
corpus where I know the right answer to every test question. To run on the real corpus, download the PDFs from
the Drive folder into a folder and pass `--docs that_folder`.

## Evaluation

`--eval` runs 15 questions with a known answer section and reports precision@k, recall@k and MRR for each
retriever, plus 4 negative questions (2 out of scope, 2 sensitive) that should be refused.

The `evaluation.csv` in this folder was produced with **BM25 only** (`--mode bm25 --no-llm`):

| retriever | k | precision@k | recall@k | MRR |
|---|---|---|---|---|
| bm25 | 1 | 0.80 | 0.80 | 0.80 |
| bm25 | 3 | 0.27 | 0.80 | 0.80 |
| bm25 | 5 | 0.20 | 1.00 | 0.85 |

Guardrails in that run: 4/4 negative questions refused correctly, 15/15 in-scope questions answered.

Running `python rag_prototype.py --eval` with the models installed adds the `dense` and `hybrid` rows to the same
file. Each question has exactly one relevant section, so precision@k cannot exceed 1/k for k > 1; recall@k and MRR
are the numbers to look at.

The questions BM25 misses at k=3 are the ones worded differently from the document ("has not changed for an
hour" vs "frozen"), which is the case the dense retriever is there for.

## Known limits

- The corpus is tiny (27 chunks), so the metrics only show that the pipeline works, not how it would do on 50+ PDFs.
- The 0.30 cosine threshold and the 70% grounding threshold are starting values and need tuning on real questions.
- The grounding check is word overlap. It catches invented numbers and off-topic answers but not a wrong
  combination of words that are all in the context.
- No reranker and no OCR in the prototype (both are in the proposed architecture, see `../notes.md`).
- PDF tables are read as plain text by pypdf and may come out scrambled.
