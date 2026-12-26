# Project 06 - RAG Chatbot over Your Notes (LLM Engineering)

> Visual overview: **[FLOWCHART.png](FLOWCHART.png)** (whole topic in one image) | Full study material: **[STUDY_GUIDE.md](STUDY_GUIDE.md)** (all concepts, algorithms, techniques) | Concept-by-concept references & reference projects: **[REFERENCES.md](REFERENCES.md)**

**Goal:** Build a Retrieval-Augmented Generation chatbot that answers questions from your own documents - and works **offline** even without an LLM API key.

## Concepts covered
- **Document loading** from a folder (`.md` files)
- **Chunking** with overlap (why overlap matters)
- **Embeddings**: TF-IDF (offline fallback) + sentence-transformers (semantic embeddings, optional)
- **Vector store** with cosine similarity search (implemented with NumPy)
- **Top-k retrieval** with similarity scores
- **Prompt engineering**: system prompt with context, "answer only from context", citations, temperature
- **LLM API call** (OpenAI-compatible, optional via `OPENAI_API_KEY`)
- **Extractive fallback answer** when no API key is present
- **Grounding / reducing hallucinations** (answer only from retrieved context)
- **Basic evaluation**: retrieval hit check + demo question set
- **CLI**: single question, interactive chat, configurable `k`

## Files
- `rag_chatbot.py` - the complete RAG pipeline
- `sample_docs/ai_basics.md` - knowledge source 1
- `sample_docs/agentic_ai.md` - knowledge source 2
- `requirements.txt`

## How to run
```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt

# offline mode (TF-IDF + extractive answer)
python rag_chatbot.py
python rag_chatbot.py --question "What is RAG?"

# interactive mode
python rag_chatbot.py --interactive

# optional semantic embeddings
pip install sentence-transformers

# optional LLM answers (real generation)
$env:OPENAI_API_KEY="sk-..."
pip install openai
python rag_chatbot.py --question "How does an agent work?"
```

## How it works (pipeline)
```
docs -> load -> chunk (80 words, 15 overlap) -> embed (TF-IDF or MiniLM)
     -> VectorStore -> cosine similarity -> top-k chunks
     -> prompt = system instructions + context + question
     -> LLM (if API key) OR extractive fallback
     -> answer with sources
```

## Your Turn
1. Add PDF/TXT loading (`.txt` is easy with `read_text`).
2. Try `k=1`, `k=3`, `k=6` - when does more context hurt?
3. Change chunk size to 30 and 160 - compare retrieval quality.
4. Add a 3rd document of your own notes and ask 3 questions about it.
5. Write your own evaluation: for 5 questions, record whether the correct source file was in top-1.
6. Add reranking: after retrieving top-6, keep the 3 chunks with highest keyword overlap with the question.

## Interview questions
- What problem does RAG solve compared to fine-tuning?
- What is a chunking strategy and why does overlap matter?
- How do you evaluate a RAG system? (retrieval recall, faithfulness, answer relevance)
- What causes hallucinations and how does grounding reduce them?
- TF-IDF vs dense embeddings: pros and cons?
