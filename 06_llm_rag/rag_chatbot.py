"""Project 06 - RAG Chatbot over your notes (LLM Engineering)
==========================================================
Pipeline:
  load docs -> chunk (with overlap) -> embed -> vector store
  -> retrieve top-k by cosine similarity -> build prompt
  -> LLM answer (if OPENAI_API_KEY) OR extractive fallback
  -> print answer with sources

Works offline with TF-IDF embeddings + extractive answers.
Optional upgrades:
  pip install sentence-transformers   -> semantic embeddings
  pip install openai + OPENAI_API_KEY -> real LLM answers

Run:
  python rag_chatbot.py
  python rag_chatbot.py --question "What is RAG?"
  python rag_chatbot.py --interactive
"""

import argparse
import os
import re
from pathlib import Path

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer

ROOT = Path(__file__).resolve().parent
DOCS_DIR = ROOT / "sample_docs"
CHUNK_SIZE = 80     # words per chunk
OVERLAP = 15        # words shared between consecutive chunks


# ------------------------------------------------------------
# 1. LOAD + CHUNK
# ------------------------------------------------------------
def load_and_chunk(docs_dir: Path = DOCS_DIR, chunk_size: int = CHUNK_SIZE, overlap: int = OVERLAP):
    """Load every .md file and split it into overlapping word chunks."""
    chunks = []
    for path in sorted(Path(docs_dir).glob("*.md")):
        words = path.read_text(encoding="utf-8").split()
        start = 0
        while start < len(words):
            end = min(start + chunk_size, len(words))
            text = " ".join(words[start:end]).strip()
            if text:
                chunks.append({"source": path.name, "text": text})
            if end == len(words):
                break
            start = end - overlap   # overlap keeps context across chunk borders
    return chunks


# ------------------------------------------------------------
# 2. EMBEDDINGS (TF-IDF offline, sentence-transformers optional)
# ------------------------------------------------------------
class Embedder:
    """Turns text into L2-normalized vectors so dot product == cosine similarity."""

    def __init__(self):
        self.backend = "tfidf"
        self.vectorizer = TfidfVectorizer(stop_words="english")
        self.model = None
        try:
            from sentence_transformers import SentenceTransformer
            self.model = SentenceTransformer("all-MiniLM-L6-v2")
            self.backend = "sentence-transformers"
        except Exception:
            # not installed or model download failed -> stay offline with TF-IDF
            pass

    def fit(self, texts):
        if self.backend == "tfidf":
            self.vectorizer.fit(texts)

    def encode(self, texts):
        if self.backend == "sentence-transformers":
            return np.asarray(self.model.encode(texts, normalize_embeddings=True), dtype=np.float32)
        matrix = self.vectorizer.transform(texts).toarray().astype(np.float32)
        norms = np.linalg.norm(matrix, axis=1, keepdims=True)
        return matrix / np.clip(norms, 1e-12, None)


# ------------------------------------------------------------
# 3. VECTOR STORE
# ------------------------------------------------------------
class VectorStore:
    def __init__(self):
        self.chunks = []
        self.matrix = None

    def add(self, chunks, vectors):
        self.chunks.extend(chunks)
        vectors = np.asarray(vectors, dtype=np.float32)
        self.matrix = vectors if self.matrix is None else np.vstack([self.matrix, vectors])

    def search(self, query_vec, k=3):
        """Return [(chunk_dict, similarity_score), ...] sorted best-first."""
        if self.matrix is None or not self.chunks:
            return []
        sims = self.matrix @ query_vec            # cosine similarity (vectors normalized)
        order = np.argsort(sims)[::-1][:k]
        return [(self.chunks[i], float(sims[i])) for i in order]


def build_index(docs_dir: Path = DOCS_DIR):
    chunks = load_and_chunk(docs_dir)
    embedder = Embedder()
    embedder.fit([c["text"] for c in chunks])
    vectors = embedder.encode([c["text"] for c in chunks])
    store = VectorStore()
    store.add(chunks, vectors)
    return store, embedder


# ------------------------------------------------------------
# 4. GENERATE ANSWER (LLM or extractive fallback)
# ------------------------------------------------------------
def generate_answer(question: str, retrieved, api_key: str | None = None) -> str:
    context = "\n\n".join(
        f"[{i + 1}] (source: {chunk['source']}) {chunk['text']}"
        for i, (chunk, _score) in enumerate(retrieved)
    )

    if api_key:
        try:
            from openai import OpenAI
            client = OpenAI(api_key=api_key)
            response = client.chat.completions.create(
                model=os.environ.get("OPENAI_MODEL", "gpt-4o-mini"),
                temperature=0.2,
                messages=[
                    {
                        "role": "system",
                        "content": (
                            "You are a helpful assistant. Answer the question using ONLY "
                            "the provided context. If the answer is not in the context, say "
                            "you don't know. Cite sources like [1], [2]."
                        ),
                    },
                    {"role": "user", "content": f"Context:\n{context}\n\nQuestion: {question}"},
                ],
            )
            return response.choices[0].message.content.strip()
        except Exception as exc:
            print(f"[warn] LLM call failed ({exc}); falling back to extractive answer.")

    # Offline extractive fallback: return the most relevant sentences from top chunks
    q_words = set(re.findall(r"[a-z]+", question.lower())) - {"what", "is", "the", "a", "an", "how", "does", "do", "of", "to", "in", "and", "for", "are", "can"}
    picked = []
    for chunk, _score in retrieved[:2]:
        sentences = re.split(r"(?<=[.!?])\s+", chunk["text"])
        for sent in sentences:
            words = set(re.findall(r"[a-z]+", sent.lower()))
            if len(words & q_words) >= 2:
                picked.append(f"- {sent.strip()}  [{chunk['source']}]")
    if not picked:
        picked = [f"- {chunk['text']}  [{chunk['source']}]" for chunk, _ in retrieved[:1]]
    return "EXTRACTIVE ANSWER (offline mode - set OPENAI_API_KEY for generated answers):\n" + "\n".join(picked)


# ------------------------------------------------------------
# 5. ASK + SIMPLE EVALUATION
# ------------------------------------------------------------
def ask(question: str, store: VectorStore, embedder: Embedder, k: int = 3, api_key: str | None = None):
    q_vec = embedder.encode([question])[0]
    retrieved = store.search(q_vec, k=k)
    answer = generate_answer(question, retrieved, api_key=api_key)
    return answer, retrieved


def print_result(question: str, answer: str, retrieved):
    print("\n" + "=" * 66)
    print("QUESTION:", question)
    print("-" * 66)
    print("TOP CHUNKS RETRIEVED:")
    for i, (chunk, score) in enumerate(retrieved):
        preview = chunk["text"][:110].replace("\n", " ") + "..."
        print(f"  [{i + 1}] score={score:.3f} source={chunk['source']} :: {preview}")
    print("-" * 66)
    print("ANSWER:\n" + answer)


DEMO_QUESTIONS = [
    "What is the difference between supervised and unsupervised learning?",
    "How does RAG reduce hallucinations?",
    "What tools can an AI agent use?",
    "What is MCP and why is it useful?",
]

EVAL_SET = [
    ("What is RAG?", "ai_basics.md"),
    ("How does an AI agent work?", "agentic_ai.md"),
    ("Explain cosine similarity", "ai_basics.md"),
    ("What is the ReAct loop?", "agentic_ai.md"),
]


def run_eval(store: VectorStore, embedder: Embedder, k: int = 3):
    print("\n" + "=" * 66)
    print("RETRIEVAL EVALUATION (is the correct source file in top-k?)")
    print("=" * 66)
    hits = 0
    for question, expected_source in EVAL_SET:
        q_vec = embedder.encode([question])[0]
        retrieved = store.search(q_vec, k=k)
        sources = [chunk["source"] for chunk, _ in retrieved]
        hit = expected_source in sources
        hits += int(hit)
        print(f"  {'HIT ' if hit else 'MISS'} | {question:<40} expected={expected_source} got={sources}")
    print(f"retrieval hit rate: {hits}/{len(EVAL_SET)} = {hits / len(EVAL_SET) * 100:.0f}%")


def main():
    parser = argparse.ArgumentParser(description="RAG chatbot over your markdown notes")
    parser.add_argument("--question", type=str, default=None, help="ask one question and exit")
    parser.add_argument("--interactive", action="store_true", help="chat loop")
    parser.add_argument("--k", type=int, default=3, help="number of chunks to retrieve")
    parser.add_argument("--docs", type=str, default=str(DOCS_DIR), help="folder with .md files")
    args = parser.parse_args()

    store, embedder = build_index(Path(args.docs))
    api_key = os.environ.get("OPENAI_API_KEY")
    print(f"Indexed {len(store.chunks)} chunks from {args.docs}")
    print(f"Embedding backend: {embedder.backend} | LLM: {'OpenAI (' + os.environ.get('OPENAI_MODEL', 'gpt-4o-mini') + ')' if api_key else 'offline extractive fallback'}")

    if args.question:
        answer, retrieved = ask(args.question, store, embedder, k=args.k, api_key=api_key)
        print_result(args.question, answer, retrieved)
        return

    if args.interactive:
        print("\nType your question (or 'quit'):")
        while True:
            try:
                q = input("\nYou: ").strip()
            except (EOFError, KeyboardInterrupt):
                break
            if q.lower() in {"quit", "exit", "q"} or not q:
                break
            answer, retrieved = ask(q, store, embedder, k=args.k, api_key=api_key)
            print_result(q, answer, retrieved)
        return

    # default: demo questions + evaluation
    for q in DEMO_QUESTIONS:
        answer, retrieved = ask(q, store, embedder, k=args.k, api_key=api_key)
        print_result(q, answer, retrieved)
    run_eval(store, embedder, k=args.k)
    print("\nDone. Next: Project 07 - Generative AI.")


if __name__ == "__main__":
    main()
