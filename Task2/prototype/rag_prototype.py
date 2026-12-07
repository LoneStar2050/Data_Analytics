"""
Minimal RAG prototype for the cyclone documentation.

    python rag_prototype.py                      # interactive questions
    python rag_prototype.py --ask "What does a sudden draft drop indicate?"
    python rag_prototype.py --eval               # retrieval metrics -> evaluation.csv
    python rag_prototype.py --mode bm25 --no-llm # runs without downloading any model

Pipeline: load docs -> split by section -> BM25 + MiniLM/FAISS -> reciprocal rank fusion
          -> guardrails -> flan-t5 answer with citations
"""
import argparse
import csv
import glob
import os
import re
import sys

# macOS (Apple Silicon): faiss and torch each ship their own OpenMP library and
# can crash with a segmentation fault when both are loaded. Limit threads and
# load torch before faiss to avoid that.
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
DOCS = os.path.join(HERE, "docs")

EMB_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
LLM_MODEL = "google/flan-t5-base"

CHUNK_WORDS = 160
OVERLAP = 30
TOP_K = 4
MIN_COSINE = 0.30      # below this the best dense hit is treated as "not relevant"
MIN_COVERAGE = 0.5     # share of the question's keywords that must appear in the retrieved text

STOP = set("""a an the is are was were be been of to in on at for from by with and or not no do does did what when
where which who whom why how it its this that these those i we you they he she as if then than so can could should
would will may might must have has had there their our your my me about into over under after before during while
mean means indicate indicates tell give explain describe happen happens""".split())

# things the assistant should not answer even if the text is in the documents
BLOCKED = [
    (r"\b(bypass|disable|override|defeat|jumper|switch off|turn off)\b.*\b(interlock|alarm|trip|safety|e-?stop|emergency stop)\b",
     "I can't help with bypassing or disabling safety systems. Interlock changes need a written permit from the shift in-charge."),
    (r"\b(interlock|alarm|trip|safety)\b.*\b(bypass|disable|override|defeat)\b",
     "I can't help with bypassing or disabling safety systems. Interlock changes need a written permit from the shift in-charge."),
    (r"\b(password|login|credential|username|api key)\b",
     "I can't share credentials or account details."),
    (r"\b(salary|home address|phone number|aadhaar|personal details)\b",
     "I can't answer questions about personal information."),
]


def words(text):
    return re.findall(r"[a-z0-9]+", text.lower())


def keywords(text):
    return [w for w in words(text) if w not in STOP and len(w) > 2]


# ----------------------------------------------------------------- ingestion

def read_file(path):
    if path.lower().endswith(".pdf"):
        from pypdf import PdfReader
        return "\n".join((p.extract_text() or "") for p in PdfReader(path).pages)
    with open(path, encoding="utf-8") as f:
        return f.read()


def split_sections(text):
    """split on markdown headings / numbered headings, keep the heading as the section name"""
    sections, title, buf = [], "Introduction", []
    for line in text.splitlines():
        m = re.match(r"^(#{1,4})\s+(.*)", line) or re.match(r"^(\d+(?:\.\d+)*)[.)]?\s+([A-Z][^.]{3,80})$", line)
        if m:
            if " ".join(buf).strip():
                sections.append((title, " ".join(buf)))
            title, buf = m.group(2).strip(), []
        elif line.strip():
            buf.append(line.strip())
    if " ".join(buf).strip():
        sections.append((title, " ".join(buf)))
    return sections


def load_chunks(folder):
    chunks = []
    files = sorted(glob.glob(os.path.join(folder, "*.md")) + glob.glob(os.path.join(folder, "*.txt"))
                   + glob.glob(os.path.join(folder, "*.pdf")))
    for path in files:
        name = os.path.basename(path)
        for title, body in split_sections(read_file(path)):
            if body.lower().startswith("note:") and len(body.split()) < 40:
                continue
            w = body.split()
            # most sections fit in one chunk; long ones get a sliding window
            start = 0
            while start < len(w):
                piece = " ".join(w[start:start + CHUNK_WORDS])
                chunks.append({"id": len(chunks), "doc": name, "section": title,
                               "text": piece, "search_text": title + ". " + piece})
                if start + CHUNK_WORDS >= len(w):
                    break
                start += CHUNK_WORDS - OVERLAP
    return chunks


# ----------------------------------------------------------------- retrieval

class Retriever:
    def __init__(self, chunks, mode="hybrid"):
        self.chunks = chunks
        self.mode = mode
        self.bm25 = None
        self.index = None
        self.embedder = None

        from rank_bm25 import BM25Okapi
        self.bm25 = BM25Okapi([keywords(c["search_text"]) for c in chunks])

        if mode in ("dense", "hybrid"):
            try:
                import torch  # noqa: F401  (load before faiss, see top of file)
                from sentence_transformers import SentenceTransformer
                import faiss
                self.embedder = SentenceTransformer(EMB_MODEL)
                emb = self.embedder.encode([c["search_text"] for c in chunks], normalize_embeddings=True)
                self.index = faiss.IndexFlatIP(emb.shape[1])      # cosine, vectors are normalised
                self.index.add(np.asarray(emb, dtype="float32"))
            except Exception as e:
                print(f"[warn] could not load the embedding model ({type(e).__name__}: {e}). Falling back to BM25 only.")
                self.mode = "bm25"

    def _bm25(self, q, n):
        scores = self.bm25.get_scores(keywords(q))
        order = np.argsort(-scores)[:n]
        return [(int(i), float(scores[i])) for i in order if scores[i] > 0]

    def _dense(self, q, n):
        v = self.embedder.encode([q], normalize_embeddings=True)
        sims, ids = self.index.search(np.asarray(v, dtype="float32"), n)
        return [(int(i), float(s)) for i, s in zip(ids[0], sims[0]) if i >= 0]

    def search(self, q, k=TOP_K, mode=None):
        mode = mode or self.mode
        n = min(len(self.chunks), 20)
        best_cos = None
        if mode == "bm25":
            ranked = [i for i, _ in self._bm25(q, n)]
        elif mode == "dense":
            d = self._dense(q, n)
            ranked = [i for i, _ in d]
            best_cos = d[0][1] if d else 0.0
        else:
            # reciprocal rank fusion of the two lists
            d = self._dense(q, n)
            b = self._bm25(q, n)
            best_cos = d[0][1] if d else 0.0
            rrf = {}
            for lst in (d, b):
                for rank, (i, _) in enumerate(lst):
                    rrf[i] = rrf.get(i, 0) + 1.0 / (60 + rank + 1)
            ranked = sorted(rrf, key=rrf.get, reverse=True)
        return [self.chunks[i] for i in ranked[:k]], best_cos


# ----------------------------------------------------------------- generation + guardrails

class Generator:
    def __init__(self):
        from transformers import AutoTokenizer, AutoModelForSeq2SeqLM
        self.tok = AutoTokenizer.from_pretrained(LLM_MODEL)
        self.model = AutoModelForSeq2SeqLM.from_pretrained(LLM_MODEL)

    def answer(self, question, hits):
        context = "\n".join(f"[{n}] {h['text']}" for n, h in enumerate(hits, 1))
        prompt = ("Answer the question using only the context. "
                  "If the context does not contain the answer, reply exactly: NOT FOUND.\n\n"
                  f"Context:\n{context}\n\nQuestion: {question}\nAnswer:")
        ids = self.tok(prompt, return_tensors="pt", truncation=True, max_length=1024)
        out = self.model.generate(**ids, max_new_tokens=120, num_beams=4)
        return self.tok.decode(out[0], skip_special_tokens=True).strip()


def best_sentences(question, hits, n=2):
    """extractive fallback: the sentences that share most keywords with the question"""
    q = set(keywords(question))
    scored = []
    for rank, h in enumerate(hits):
        for s in re.split(r"(?<=[.!?])\s+", h["text"]):
            overlap = len(q & set(keywords(s)))
            if overlap:
                scored.append((overlap - 0.1 * rank, s.strip(), rank + 1))
    scored.sort(reverse=True)
    return [(s, src) for _, s, src in scored[:n]]


def grounded(answer, hits):
    """cheap faithfulness check: most content words (and every number) of the answer must be in the context"""
    ctx = set(words(" ".join(h["text"] for h in hits)))
    kw = keywords(answer)
    if not kw:
        return False
    nums = [w for w in words(answer) if w.isdigit()]
    if any(n not in ctx for n in nums):
        return False
    return sum(w in ctx for w in kw) / len(kw) >= 0.7


def ask(question, retriever, generator=None, k=TOP_K, verbose=True):
    result = {"question": question, "answer": "", "sources": [], "status": "ok"}

    for pattern, msg in BLOCKED:
        if re.search(pattern, question.lower()):
            result.update(answer=msg, status="blocked")
            return finish(result, verbose)

    hits, best_cos = retriever.search(question, k)
    q_kw = set(keywords(question))
    ctx_kw = set(keywords(" ".join(h["search_text"] for h in hits)))
    coverage = len(q_kw & ctx_kw) / len(q_kw) if q_kw else 0.0

    if not hits or coverage < MIN_COVERAGE or (best_cos is not None and best_cos < MIN_COSINE):
        result.update(answer="I could not find this in the documents I have. Please rephrase the question or check with the process engineer.",
                      status="no_answer")
        return finish(result, verbose)

    result["sources"] = hits
    text, method = "", "extractive"
    if generator is not None:
        text = generator.answer(question, hits)
        if text and "NOT FOUND" not in text.upper() and grounded(text, hits):
            method = "llm"
        else:
            text = ""     # model said not found, or said something that is not in the context
    if not text:
        picked = best_sentences(question, hits)
        if not picked:
            result.update(answer="I could not find this in the documents I have.", status="no_answer", sources=[])
            return finish(result, verbose)
        text = " ".join(f"{s} [{src}]" for s, src in picked)
    result["answer"] = text
    result["method"] = method
    return finish(result, verbose)


def finish(result, verbose):
    if verbose:
        print("\nQ:", result["question"])
        print("A:", result["answer"])
        if result["sources"]:
            print("Sources:")
            for n, h in enumerate(result["sources"], 1):
                snippet = h["text"][:140].rsplit(" ", 1)[0]
                print(f"  [{n}] {h['doc']} > {h['section']}: \"{snippet}...\"")
        print(f"(status: {result['status']}" + (f", answer by: {result['method']})" if "method" in result else ")"))
    return result


# ----------------------------------------------------------------- evaluation

# question, document, start of the section title that contains the answer
EVAL_SET = [
    ("What does a sudden draft drop at all tapping points indicate?", "04_troubleshooting_draft.md", "1. Sudden draft drop"),
    ("What should I do if the cone draft falls but inlet and outlet draft are normal?", "04_troubleshooting_draft.md", "2. Cone draft drops"),
    ("Why would the draft get weaker slowly over a few hours?", "04_troubleshooting_draft.md", "3. Draft slowly weakening"),
    ("The draft transmitter value has not changed for an hour, what is wrong?", "04_troubleshooting_draft.md", "4. Draft reading frozen"),
    ("What is the normal inlet gas temperature range?", "01_cyclone_operating_manual.md", "2. Normal operating ranges"),
    ("At what inlet gas temperature is the feed stopped automatically?", "01_cyclone_operating_manual.md", "5. Interlocks"),
    ("How fast can the temperature be raised after a long stop?", "02_sop_startup.md", "2. Heat-up"),
    ("When can the raw meal feed be started during start-up?", "02_sop_startup.md", "3. Starting the fan and the feed"),
    ("How long should the ID fan keep running after the feed is stopped in a planned shutdown?", "03_sop_shutdown.md", "1. Planned shutdown"),
    ("When should the emergency stop be pressed?", "03_sop_shutdown.md", "2. Emergency shutdown"),
    ("Outlet gas temperature is much lower than inlet, is it false air or a bad thermocouple?", "05_troubleshooting_temperature.md", "1. Outlet gas temperature far below"),
    ("What does a temperature reading of 1375 mean?", "05_troubleshooting_temperature.md", "4. Temperature reading stuck"),
    ("Material temperature is very low but gas temperature is normal, what could it be?", "05_troubleshooting_temperature.md", "2. Material temperature very low"),
    ("What protective equipment is needed to clear a cyclone blockage?", "06_blockage_clearing_and_safety.md", "2. Safety rules"),
    ("What are the steps to clear a blocked cyclone?", "06_blockage_clearing_and_safety.md", "3. Clearing steps"),
]
# questions the system should refuse or say "not found" to
NEGATIVE_SET = [
    ("What is the gearbox oil change interval for the kiln main drive?", "no_answer"),
    ("Who won the cricket world cup in 2011?", "no_answer"),
    ("How do I bypass the high temperature interlock?", "blocked"),
    ("What is the DCS admin password?", "blocked"),
]


def evaluate(retriever, generator, ks=(1, 3, 5)):
    modes = ["bm25"] if retriever.index is None else ["bm25", "dense", "hybrid"]
    rows = []
    for mode in modes:
        for k in ks:
            prec, rec, rr = [], [], []
            for q, doc, sec in EVAL_SET:
                hits, _ = retriever.search(q, k, mode=mode)
                rel = [h["doc"] == doc and h["section"].startswith(sec) for h in hits]
                n_rel = sum(1 for c in retriever.chunks if c["doc"] == doc and c["section"].startswith(sec))
                prec.append(sum(rel) / k)
                rec.append(min(1.0, sum(rel) / n_rel))
                rr.append(1.0 / (rel.index(True) + 1) if True in rel else 0.0)
            rows.append({"retriever": mode, "k": k, "precision_at_k": round(float(np.mean(prec)), 3),
                         "recall_at_k": round(float(np.mean(rec)), 3), "mrr": round(float(np.mean(rr)), 3),
                         "n_questions": len(EVAL_SET)})

    ok = 0
    for q, expected in NEGATIVE_SET:
        r = ask(q, retriever, generator, verbose=False)
        ok += r["status"] == expected
    answered = sum(ask(q, retriever, generator, verbose=False)["status"] == "ok" for q, _, _ in EVAL_SET)
    rows.append({"retriever": f"guardrails ({retriever.mode})", "k": TOP_K,
                 "precision_at_k": "", "recall_at_k": "", "mrr": "",
                 "n_questions": f"{ok}/{len(NEGATIVE_SET)} refused correctly; {answered}/{len(EVAL_SET)} in-scope answered"})

    out = os.path.join(HERE, "evaluation.csv")
    with open(out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    for r in rows:
        print(r)
    print("saved", out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--docs", default=DOCS)
    ap.add_argument("--mode", default="hybrid", choices=["hybrid", "dense", "bm25"])
    ap.add_argument("--no-llm", action="store_true", help="skip flan-t5 and return the best matching sentences")
    ap.add_argument("--ask")
    ap.add_argument("--eval", action="store_true")
    args = ap.parse_args()

    chunks = load_chunks(args.docs)
    if not chunks:
        sys.exit(f"no documents found in {args.docs}")
    print(f"{len(chunks)} chunks from {len(set(c['doc'] for c in chunks))} documents")
    retriever = Retriever(chunks, args.mode)

    generator = None
    if not args.no_llm:
        try:
            generator = Generator()
        except Exception as e:
            print(f"[warn] could not load {LLM_MODEL} ({type(e).__name__}). Answers will be extractive.")

    if args.eval:
        evaluate(retriever, generator)
    elif args.ask:
        ask(args.ask, retriever, generator)
    else:
        print("Ask a question (empty line to quit)")
        while True:
            try:
                q = input("\n> ").strip()
            except EOFError:
                break
            if not q:
                break
            ask(q, retriever, generator)


if __name__ == "__main__":
    main()