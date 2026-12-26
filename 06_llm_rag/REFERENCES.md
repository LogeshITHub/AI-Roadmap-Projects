# Project 06 - REFERENCES: Concept-by-Concept (LLM Engineering & RAG)

> **எப்படி use பண்றது:** `STUDY_GUIDE.md`-ல இருக்கிற ஒவ்வொரு concept / algorithm / technique-க்கும் கீழே verified reference link கொடுத்திருக்கேன்.
> Concept படிங்க -> linked repo/docs/notebook-ல example பாருங்க -> `rag_chatbot.py`-ல implement பண்ணுங்க -> Study Guide checklist tick.

---

## 1. CONCEPT-BY-CONCEPT REFERENCES

### 1.1 LLM API Fundamentals (Study Guide section 2)

| Concept | Code / GitHub | Docs / course |
|---|---|---|
| Chat vs completion, system/user/assistant roles, system prompt | [openai/openai-cookbook](https://github.com/openai/openai-cookbook), [microsoft/generative-ai-for-beginners](https://github.com/microsoft/generative-ai-for-beginners) | [DeepLearning.AI short courses](https://www.deeplearning.ai/short-courses/), [HF LLM Course](https://huggingface.co/learn/llm-course) |
| Tokens, context window, temperature, top_p, `max_tokens`, stop sequences, streaming | [openai/openai-cookbook](https://github.com/openai/openai-cookbook) | [HF Text generation docs](https://huggingface.co/docs/transformers/main_classes/text_generation), [DeepLearning.AI short courses](https://www.deeplearning.ai/short-courses/) |
| Rate limits / retries / backoff, structured output (JSON mode / schema / Pydantic) | [openai/openai-cookbook](https://github.com/openai/openai-cookbook), [anthropics/claude-cookbooks](https://github.com/anthropics/claude-cookbooks) | [DeepLearning.AI short courses](https://www.deeplearning.ai/short-courses/), [OpenAI Cookbook](https://github.com/openai/openai-cookbook) |
| Tool calling / function calling (also see Project 08), model choice (small vs big) | [openai/openai-cookbook](https://github.com/openai/openai-cookbook), [Shubhamsaboo/awesome-llm-apps](https://github.com/Shubhamsaboo/awesome-llm-apps) | [HF LLM Course](https://huggingface.co/learn/llm-course), [Model Context Protocol](https://modelcontextprotocol.io) |

### 1.2 Prompt Engineering Techniques (Study Guide section 3)

| Technique | Code / GitHub | Docs / guide |
|---|---|---|
| Clear instructions + role, delimiters/XML tags, output formatting, constraints | [dair-ai/Prompt-Engineering-Guide](https://github.com/dair-ai/Prompt-Engineering-Guide), [NirDiamant/Prompt_Engineering](https://github.com/NirDiamant/Prompt_Engineering) | [Prompt Engineering Guide](https://www.promptingguide.ai), [Learn Prompting](https://learnprompting.org) |
| Zero-shot / few-shot, chain-of-thought (CoT), self-consistency | [dair-ai/Prompt-Engineering-Guide](https://github.com/dair-ai/Prompt-Engineering-Guide), [openai/openai-cookbook](https://github.com/openai/openai-cookbook) | [Prompt Engineering Guide](https://www.promptingguide.ai), [Learn Prompting](https://learnprompting.org) |
| Context grounding ("answer only from context", citations) | `rag_chatbot.py` in this folder, [anthropics/claude-cookbooks](https://github.com/anthropics/claude-cookbooks) | [Prompt Engineering Guide](https://www.promptingguide.ai), [DeepLearning.AI short courses](https://www.deeplearning.ai/short-courses/) |
| Prompt chaining / decomposition, self-critique, ReAct (Project 08) | [anthropics/claude-cookbooks](https://github.com/anthropics/claude-cookbooks), [Shubhamsaboo/awesome-llm-apps](https://github.com/Shubhamsaboo/awesome-llm-apps) | [Prompt Engineering Guide](https://www.promptingguide.ai), [Learn Prompting](https://learnprompting.org) |
| **Prompt injection** and defenses (delimit data, allowlists, output validation, least privilege) | [NVIDIA-NeMo/Guardrails](https://github.com/NVIDIA-NeMo/Guardrails), [guardrails-ai/guardrails](https://github.com/guardrails-ai/guardrails), [dair-ai/Prompt-Engineering-Guide](https://github.com/dair-ai/Prompt-Engineering-Guide) | [OWASP Top 10 for LLM Applications](https://owasp.org/www-project-top-10-for-large-language-model-applications/), [Learn Prompting](https://learnprompting.org) |

### 1.3 Embeddings & Vector Search (Study Guide section 4)

| Concept / Technique | Code / GitHub | Docs / paper |
|---|---|---|
| Embedding models (MiniLM, E5, BGE, OpenAI embeddings), dense vectors | [huggingface/sentence-transformers](https://github.com/huggingface/sentence-transformers), [NirDiamant/RAG_Techniques](https://github.com/NirDiamant/RAG_Techniques) | [Sentence-Transformers docs](https://www.sbert.net), [HF LLM Course](https://huggingface.co/learn/llm-course) |
| Similarity metrics: cosine, dot product, Euclidean; L2 normalization | `rag_chatbot.py` (VectorStore) | [Sentence-Transformers docs](https://www.sbert.net), [HF LLM Course](https://huggingface.co/learn/llm-course) |
| Chunk embeddings, TF-IDF sparse fallback | `rag_chatbot.py` (Embedder), [NirDiamant/RAG_Techniques](https://github.com/NirDiamant/RAG_Techniques) | [scikit-learn Feature extraction](https://scikit-learn.org/stable/modules/feature_extraction.html) |
| **ANN**: FAISS `Flat`, `IVF`, `HNSW`, `PQ`; HNSW params (`M`, `efConstruction`, `efSearch`) | [facebookresearch/faiss](https://github.com/facebookresearch/faiss) | [FAISS wiki](https://github.com/facebookresearch/faiss/wiki), [FAISS docs](https://github.com/facebookresearch/faiss) |
| Vector databases + metadata filtering | [chroma-core/chroma](https://github.com/chroma-core/chroma), [qdrant/qdrant](https://github.com/qdrant/qdrant) | [Chroma docs](https://docs.trychroma.com), [Qdrant docs](https://qdrant.tech/documentation/), [Pinecone Learn](https://www.pinecone.io/learn/) |
| **BM25**, hybrid search (dense + sparse), RRF fusion, rerankers (cross-encoder) | [langchain-ai/langchain](https://github.com/langchain-ai/langchain), [run-llama/llama_index](https://github.com/run-llama/llama_index), [NirDiamant/RAG_Techniques](https://github.com/NirDiamant/RAG_Techniques) | [LangChain RAG tutorial](https://python.langchain.com/docs/tutorials/rag/), [LlamaIndex docs](https://docs.llamaindex.ai/en/stable/) |

### 1.4 RAG Pipeline: Chunking, Retrieval, Generation (Study Guide section 5)

| Technique | Code / GitHub | Docs / notebook |
|---|---|---|
| Load -> clean -> chunk (fixed, **overlap**, recursive, markdown-aware, sentence-window/parent-document, semantic, metadata-tagged) | `rag_chatbot.py` (`load_documents`, `chunk_text`), [NirDiamant/RAG_Techniques](https://github.com/NirDiamant/RAG_Techniques) | [LlamaIndex docs](https://docs.llamaindex.ai/en/stable/), [LangChain RAG tutorial](https://python.langchain.com/docs/tutorials/rag/) |
| Top-k similarity search, MMR (diversity), metadata filtering | `rag_chatbot.py` (`retrieve`, `evaluate_retrieval`), [NirDiamant/RAG_Techniques](https://github.com/NirDiamant/RAG_Techniques) | [LangChain RAG tutorial](https://python.langchain.com/docs/tutorials/rag/), [LlamaIndex docs](https://docs.llamaindex.ai/en/stable/) |
| Query rewriting / expansion, multi-query, **HyDE**, self-query | [NirDiamant/RAG_Techniques](https://github.com/NirDiamant/RAG_Techniques), [langchain-ai/langchain](https://github.com/langchain-ai/langchain) | [HyDE paper](https://arxiv.org/abs/2212.10496), [LangChain RAG tutorial](https://python.langchain.com/docs/tutorials/rag/) |
| Hybrid + RRF, cross-encoder rerank, context compression | [NirDiamant/RAG_Techniques](https://github.com/NirDiamant/RAG_Techniques), [run-llama/llama_index](https://github.com/run-llama/llama_index) | [LlamaIndex docs](https://docs.llamaindex.ai/en/stable/), [Sentence-Transformers docs](https://www.sbert.net) |
| Contextual retrieval, **GraphRAG**, hierarchical summarization (RAPTOR) | [microsoft/graphrag](https://github.com/microsoft/graphrag) | [RAPTOR paper](https://arxiv.org/abs/2401.18059), [GraphRAG repo](https://github.com/microsoft/graphrag) |
| Agentic RAG / Self-RAG / Corrective RAG | [langchain-ai/langgraph](https://github.com/langchain-ai/langgraph), [NirDiamant/RAG_Techniques](https://github.com/NirDiamant/RAG_Techniques) | **Project 08** (`agent.py`), [LangGraph docs](https://langchain-ai.github.io/langgraph/) |
| Generation prompt with numbered context + inline citations + refuse if unsupported | `rag_chatbot.py` (`build_prompt`, `answer_question`), [anthropics/claude-cookbooks](https://github.com/anthropics/claude-cookbooks) | [Prompt Engineering Guide](https://www.promptingguide.ai), [OpenAI Cookbook](https://github.com/openai/openai-cookbook) |
| Original RAG paper (retriever + generator) | - | [Retrieval-Augmented Generation (Lewis et al., 2020)](https://arxiv.org/abs/2005.11401) |

### 1.5 RAG vs Fine-tuning vs Long Context (Study Guide section 6)

| Need | Code / GitHub | Docs / course |
|---|---|---|
| RAG for fresh/private facts + citations; fine-tuning (SFT/LoRA) for style/behavior; long context for small corpora | [mlabonne/llm-course](https://github.com/mlabonne/llm-course), [huggingface/peft](https://github.com/huggingface/peft) | [HF LLM Course](https://huggingface.co/learn/llm-course), [DeepLearning.AI short courses](https://www.deeplearning.ai/short-courses/), [PEFT docs](https://huggingface.co/docs/peft/index) |

### 1.6 Evaluation of RAG (Study Guide section 7)

| Layer | Code / GitHub | Docs / tool |
|---|---|---|
| Retrieval: hit rate / recall@k, MRR, nDCG, context precision/recall | `rag_chatbot.py` (`evaluate_retrieval`), [NirDiamant/RAG_Techniques](https://github.com/NirDiamant/RAG_Techniques) | [RAGAS docs](https://docs.ragas.io), [RAGAS repo](https://github.com/vibrantlabsai/ragas) |
| Generation: faithfulness / groundedness, answer relevancy, correctness | [vibrantlabsai/ragas](https://github.com/vibrantlabsai/ragas), [openai/openai-cookbook](https://github.com/openai/openai-cookbook) | [RAGAS docs](https://docs.ragas.io), [DeepLearning.AI short courses](https://www.deeplearning.ai/short-courses/) |
| End-to-end golden set (Q/A + sources), regression on every prompt/model/chunk change | [promptfoo/promptfoo](https://github.com/promptfoo/promptfoo), [NirDiamant/RAG_Techniques](https://github.com/NirDiamant/RAG_Techniques) | [Promptfoo repo](https://github.com/promptfoo/promptfoo), [RAGAS docs](https://docs.ragas.io) |
| System: latency, cost/query, token usage, error rate, tracing | [langfuse/langfuse](https://github.com/langfuse/langfuse) | [Langfuse docs](https://www.langfuse.com/docs), [LangSmith docs](https://docs.langchain.com/langsmith/home) |

### 1.7 Production Concerns (Study Guide section 8)

| Concern | Code / GitHub | Docs / tool |
|---|---|---|
| Hallucination (grounding, citations, abstain, verification pass) | `rag_chatbot.py`, [anthropics/claude-cookbooks](https://github.com/anthropics/claude-cookbooks) | [RAGAS docs](https://docs.ragas.io), [Prompt Engineering Guide](https://www.promptingguide.ai) |
| Prompt injection / guardrails / PII / moderation | [NVIDIA-NeMo/Guardrails](https://github.com/NVIDIA-NeMo/Guardrails), [guardrails-ai/guardrails](https://github.com/guardrails-ai/guardrails) | [OWASP Top 10 for LLMs](https://owasp.org/www-project-top-10-for-large-language-model-applications/) |
| Cost, latency, caching (exact + semantic), batching | [openai/openai-cookbook](https://github.com/openai/openai-cookbook), [NirDiamant/RAG_Techniques](https://github.com/NirDiamant/RAG_Techniques) | [DeepLearning.AI short courses](https://www.deeplearning.ai/short-courses/), [OpenAI Cookbook](https://github.com/openai/openai-cookbook) |
| Observability / tracing, index freshness, multi-tenant access control | [langfuse/langfuse](https://github.com/langfuse/langfuse), [langchain-ai/langsmith-sdk](https://github.com/langchain-ai/langsmith-sdk) | [Langfuse docs](https://www.langfuse.com/docs), [LangSmith docs](https://docs.langchain.com/langsmith/home) |

### 1.8 Tools Landscape + Key Formulas + Mistakes + Self-test (Study Guide sections 9-12)

| Item | Reference |
|---|---|
| RAG frameworks | [LangChain](https://github.com/langchain-ai/langchain) with [RAG tutorial](https://python.langchain.com/docs/tutorials/rag/); [LlamaIndex](https://github.com/run-llama/llama_index) with [docs](https://docs.llamaindex.ai/en/stable/) |
| Vector stores | [FAISS](https://github.com/facebookresearch/faiss) ([wiki](https://github.com/facebookresearch/faiss/wiki)); [Chroma](https://github.com/chroma-core/chroma) ([docs](https://docs.trychroma.com)); [Qdrant](https://github.com/qdrant/qdrant) ([docs](https://qdrant.tech/documentation/)); [Pinecone Learn](https://www.pinecone.io/learn/) |
| Embeddings | [Sentence-Transformers](https://github.com/huggingface/sentence-transformers) ([docs](https://www.sbert.net)); [HF LLM Course](https://huggingface.co/learn/llm-course) |
| Evaluation | [RAGAS](https://github.com/vibrantlabsai/ragas) ([docs](https://docs.ragas.io)); [Promptfoo](https://github.com/promptfoo/promptfoo); [Langfuse](https://github.com/langfuse/langfuse) |
| RAG techniques encyclopedia | [NirDiamant/RAG_Techniques](https://github.com/NirDiamant/RAG_Techniques), [Shubhamsaboo/awesome-llm-apps](https://github.com/Shubhamsaboo/awesome-llm-apps) |
| Formulas (cosine, TF-IDF, BM25, RRF, MMR, recall@k, MRR) | [RAG_Techniques](https://github.com/NirDiamant/RAG_Techniques), [FAISS wiki](https://github.com/facebookresearch/faiss/wiki), [LlamaIndex docs](https://docs.llamaindex.ai/en/stable/) |
| Common mistakes & self-test | [RAG_Techniques](https://github.com/NirDiamant/RAG_Techniques), [RAGAS docs](https://docs.ragas.io), [LangChain RAG tutorial](https://python.langchain.com/docs/tutorials/rag/) |

---

## 2. WHOLE-PROJECT GITHUB REPOS (Beginner -> Intermediate -> Advanced)

| Level | Repo | என்ன படிக்கணும் |
|---|---|---|
| Beginner | [NirDiamant/RAG_Techniques](https://github.com/NirDiamant/RAG_Techniques) | 30+ RAG techniques as notebooks: chunking, embeddings, retrieval, reranking, evaluation |
| Beginner | [microsoft/generative-ai-for-beginners](https://github.com/microsoft/generative-ai-for-beginners) | 21-lesson GenAI course: embeddings, vector DBs, RAG, fine-tuning |
| Beginner | [openai/openai-cookbook](https://github.com/openai/openai-cookbook) | Official OpenAI recipes: RAG with embeddings, function calling, evals |
| Beginner | [Shubhamsaboo/awesome-llm-apps](https://github.com/Shubhamsaboo/awesome-llm-apps) | Ready-to-run LLM/RAG apps (Streamlit/Chainlit) |
| Intermediate | [langchain-ai/langchain](https://github.com/langchain-ai/langchain) | Document loaders, text splitters, retrievers, chains |
| Intermediate | [run-llama/llama_index](https://github.com/run-llama/llama_index) | Data framework for LLMs: indexing, query engines, hybrid search, agents over data |
| Intermediate | [anthropics/claude-cookbooks](https://github.com/anthropics/claude-cookbooks) | RAG + tool-use cookbooks: practical RAG, context management, evaluation |
| Intermediate | [dair-ai/Prompt-Engineering-Guide](https://github.com/dair-ai/Prompt-Engineering-Guide) | Prompting techniques, RAG prompts, injection risks |
| Advanced | [facebookresearch/faiss](https://github.com/facebookresearch/faiss) | Vector similarity search: Flat, IVF, HNSW, PQ at scale |
| Advanced | [chroma-core/chroma](https://github.com/chroma-core/chroma) | Persistent vector database with metadata filtering |
| Advanced | [qdrant/qdrant](https://github.com/qdrant/qdrant) | Production-grade vector search engine |
| Advanced | [microsoft/graphrag](https://github.com/microsoft/graphrag) | Graph-based RAG for global questions over a corpus |
| Advanced | [vibrantlabsai/ragas](https://github.com/vibrantlabsai/ragas) | RAG evaluation framework (faithfulness, context precision/recall) |
| Advanced | [mlabonne/llm-course](https://github.com/mlabonne/llm-course) | LLM engineer roadmap: advanced retrieval, evaluation, deployment |
| Advanced | [promptfoo/promptfoo](https://github.com/promptfoo/promptfoo) | Prompt/model/RAG testing & evaluation tooling |

---

## 3. OTHER SOURCES

- **Hugging Face LLM Course (free):** https://huggingface.co/learn/llm-course
- **DeepLearning.AI short courses:** https://www.deeplearning.ai/short-courses/ (search: "LangChain for LLM Application Development", "Building & Evaluating Advanced RAG")
- **Prompt guides:** https://github.com/dair-ai/Prompt-Engineering-Guide | https://www.promptingguide.ai | https://learnprompting.org
- **OWASP Top 10 for LLM Applications:** https://owasp.org/www-project-top-10-for-large-language-model-applications/
- **Model Context Protocol (for agentic RAG / tools):** https://modelcontextprotocol.io
- **Papers:** [RAG (Lewis et al., 2020)](https://arxiv.org/abs/2005.11401) | [HyDE](https://arxiv.org/abs/2212.10496) | [RAPTOR](https://arxiv.org/abs/2401.18059)
- **Docs:** [Sentence-Transformers](https://www.sbert.net) | [Chroma](https://docs.trychroma.com) | [Qdrant](https://qdrant.tech/documentation/) | [Pinecone Learn](https://www.pinecone.io/learn/) | [RAGAS](https://docs.ragas.io) | [Langfuse](https://www.langfuse.com/docs) | [LangSmith](https://docs.langchain.com/langsmith/home)
- **FAISS wiki:** https://github.com/facebookresearch/faiss/wiki

---

## 4. WHAT TO LOOK FOR IN REFERENCE CODE
1. Chunking strategies (fixed size vs recursive vs semantic) and overlap.
2. Embedding model choice + normalization + cosine similarity.
3. Prompt template: context delimiters, numbered citations, "answer only from context".
4. Retrieval evaluation: hit rate, MRR, faithfulness checks.
5. Guardrails: no-answer detection, source filtering, reranking, injection defense.

## 5. FIND MORE YOURSELF
- GitHub search: `rag chatbot streamlit`, `rag evaluation ragas`, `hybrid search reranker`, `agentic rag langgraph`, `graphrag example`
- Hugging Face Spaces: search "RAG chatbot" demos
