# Project 06 - STUDY GUIDE: All Concepts, Algorithms & Techniques
### LLM Engineering, Prompting, Embeddings, RAG, Evals, Security

> Companions: `README.md`, `REFERENCES.md`, `rag_chatbot.py`, `sample_docs/`.

---

## 1. CONCEPT MAP
```
LLM Engineering
 ├── Using LLMs: chat API, tokens, temperature, structured output, function calling (P08)
 ├── Prompting: zero/few-shot, CoT, self-consistency, delimiters, citations, injection defense
 ├── Embeddings + vector search: models, cosine similarity, ANN (FAISS HNSW/IVF), vector DBs
 ├── RAG: load -> chunk -> embed -> index -> retrieve -> rerank -> prompt -> generate -> cite
 ├── Advanced RAG: hybrid search, query rewrite, HyDE, MMR, GraphRAG, agentic RAG, memory
 ├── Fine-tuning: SFT, LoRA/QLoRA, DPO (P10); RAG vs fine-tune vs long context
 └── Production: evals (RAGAS), guardrails, caching, cost/latency, observability, security
```

---

## 2. LLM API FUNDAMENTALS
| Concept | Detail |
|---|---|
| Chat vs completion | messages with roles (`system`, `user`, `assistant`) vs raw text continuation |
| System prompt | sets behavior/persona/rules; higher priority than user |
| Token | billing & context unit (~0.75 words English) |
| Context window | max input+output tokens |
| Temperature | 0 deterministic … 1+ creative; lower for factual/RAG |
| top_p (nucleus) | sample from smallest set with cumulative prob p |
| `max_tokens` | output cap |
| stop sequences | stop generation on string |
| Streaming | receive tokens incrementally |
| Rate limits / retries | backoff on 429/5xx |
| Structured output | JSON mode / JSON schema / Pydantic parsing |
| Tool calling | model returns tool + JSON args (Project 08) |
| Model choice | small/cheap for classification/extraction, big for reasoning/tool use |

---

## 3. PROMPT ENGINEERING TECHNIQUES
| Technique | What it does |
|---|---|
| Clear instructions + role | specificity beats vagueness |
| Delimiters / XML tags | separate instructions from data (`<context>...</context>`) |
| Zero-shot / few-shot | examples teach format and behavior |
| Chain-of-thought (CoT) | "reason step by step" for math/logic tasks |
| Self-consistency | sample multiple CoT answers, majority vote |
| ReAct | thought → action → observation (Project 08) |
| Output formatting | ask for JSON, tables, bullet lists, citation ids |
| Context grounding | "Answer ONLY from the context; if missing, say I don't know" |
| Constraints | length, tone, banned words, language |
| Prompt chaining / decomposition | break big task into steps/prompts |
| Self-critique / Reflexion | model reviews its own answer |
| **Prompt injection** | malicious text in user input or retrieved docs hijacks instructions |
| Defenses | delimit/escape data, never let retrieved docs override system prompt, allowlists, output validation, least-privilege tools |

---

## 4. EMBEDDINGS & VECTOR SEARCH
| Concept | Detail |
|---|---|
| Embedding model | maps text -> dense vector (e.g., MiniLM 384-dim, E5, BGE, OpenAI embeddings) |
| Similarity metrics | cosine (normalized dot), dot product, Euclidean (`‖a−b‖`) |
| Normalization | L2-normalize embeddings -> dot product == cosine |
| Chunk embedding | one vector per chunk (mean pooling over tokens) |
| Vocabulary/IDF fallback | TF-IDF sparse vectors (exact keyword match, no semantics) |
| **ANN (Approximate Nearest Neighbor)** | faster than exact search on millions of vectors, tiny recall loss |
| FAISS indexes | `Flat` (exact), `IVF` (inverted file + nprobe), `HNSW` (graph), `PQ` (product quantization, compressed) |
| HNSW params | `M` (links), `efConstruction`, `efSearch` (higher = accurate, slower) |
| Vector DB | Chroma, FAISS, Qdrant, Weaviate, Pinecone, Milvus, pgvector |
| Metadata filtering | filter by file, date, access rights before/after search |
| BM25 | classic lexical ranking (term frequency + saturation + length norm) |
| Hybrid search | dense + sparse retrieval fusion (RRF: reciprocal rank fusion) |
| Reranker | cross-encoder/LLM scores query-chunk pair precisely (slower, more accurate) |

---

## 5. RAG PIPELINE
```
[Indexing - offline]
 docs -> loader -> cleaner -> chunker (+metadata) -> embedding model -> vector store (+ maybe BM25 index)
[Query - online]
 question -> (query rewrite) -> embed -> retrieve top-k -> (filter) -> (rerank)
         -> build prompt (system + context + question) -> LLM -> answer + citations
```

### 5.1 Chunking techniques
| Strategy | How | Notes |
|---|---|---|
| Fixed-size words/tokens | split every N tokens | simple; cuts sentences |
| **Overlapping** | next chunk starts `N−overlap` | preserves boundary context (our project) |
| Recursive character | split on `\n\n`, `\n`, `. `, space (LangChain `RecursiveCharacterTextSplitter`) | respects structure |
| Markdown / code aware | split by headings / functions | keeps sections intact |
| Sentence-window / parent-document | embed small sentence, return surrounding window | precise retrieval + rich context |
| Semantic chunking | split where consecutive sentence embeddings diverge | better boundaries; more expensive |
| Metadata-tagged | attach title, source, date, section | enables filtering & citations |

**Chunk size tradeoff:** small = precise retrieval but fragmented context; large = rich context but noisy embeddings and cost. Typical: 200–800 tokens with 10–20% overlap.

### 5.2 Retrieval techniques
| Technique | Purpose |
|---|---|
| Top-k similarity search | baseline retrieval |
| MMR (Maximal Marginal Relevance) | diversity: avoid near-duplicate chunks |
| Query rewriting / expansion | make vague questions searchable |
| Multi-query | generate several paraphrases, union results |
| HyDE | generate hypothetical answer, embed it, retrieve with that |
| Self-query / metadata filtering | "papers after 2023 by X" -> filter + search |
| Hybrid (dense+BM25) + RRF | catches exact terms + semantics |
| Cross-encoder rerank | reorder top 20 -> top 3 |
| Context compression | trim chunks to relevant sentences |
| Contextual retrieval | prepend chunk context (doc title/global summary) before embedding |
| GraphRAG | entity/relationship graph + community summaries for global questions |
| Agentic RAG | agent decides when/what/how to retrieve, multi-hop (P08) |
| Self-RAG / Corrective RAG (CRAG) | model critiques retrieval, re-retrieves if weak |

### 5.3 Generation & citations
- Prompt structure: system rules + numbered context `[1] ... [2] ...` + question.
- Ask for inline citations `[1]`; refuse if context insufficient ("I don't know").
- Grounding reduces hallucinations; still verify.
- Answer style: concise, structured, quote sources.

---

## 6. RAG vs FINE-TUNING vs LONG CONTEXT
| Need | Best choice |
|---|---|
| Fresh/private facts, citations, easy updates | **RAG** |
| Change style/format/behavior, learn domain language | **Fine-tuning (SFT/LoRA)** |
| Small corpus fits in prompt, simple prototype | **Long context** (careful: "lost in the middle") |
| Combination | fine-tune + RAG is common in production |

---

## 7. EVALUATION OF RAG
| Layer | Metrics | How |
|---|---|---|
| Retrieval | hit rate / recall@k, MRR, nDCG, context precision/recall | annotated (question -> relevant chunk ids) |
| Generation | faithfulness/groundedness, answer relevancy, correctness | LLM-as-judge (RAGAS), human review |
| End-to-end | task success, exact match, F1 for QA | golden Q/A set |
| System | latency p95, cost/query, token usage, error rate | logging/tracing |

**Evaluation practices:** build a golden dataset (20–100 Q/A with sources), run regression on every prompt/model/chunk change, track table of scores, inspect failures.

---

## 8. PRODUCTION CONCERNS
| Concern | Techniques |
|---|---|
| Hallucination | grounding prompt, citations, abstain when unsure, verification pass |
| Prompt injection | sanitize retrieved content, separate instructions/data, output filters, tool permissions |
| Privacy / PII | redaction, access-control-aware retrieval (filter by user permissions), local models |
| Guardrails | input filter, output validator, schema checks, moderation |
| Cost | smaller models, fewer tokens, caching (exact + semantic), batch requests |
| Latency | streaming, smaller top-k, ANN index, reranking only top-N |
| Caching | exact prompt cache / semantic cache over embeddings |
| Observability | traces per request (query, retrieved docs, scores, tokens, latency) |
| Index freshness | incremental indexing, re-embed changed docs, versioned index |
| Multi-tenant | separate namespaces/metadata filters per user |

---

## 9. TOOLS & LIBRARIES LANDSCAPE
- **Frameworks:** LangChain, LlamaIndex, Haystack (concept)
- **Vector stores:** FAISS (in-memory), Chroma (local dev), Qdrant/Weaviate/Milvus (production), Pinecone (managed), pgvector (Postgres)
- **Embeddings:** sentence-transformers (MiniLM, E5, BGE, MXBai), OpenAI `text-embedding-3-*`, Cohere, Voyage
- **Rerankers:** cross-encoder (ms-marco-MiniLM), Cohere Rerank, BGE reranker
- **Eval:** RAGAS, TruLens, promptfoo, DeepEval, LangSmith
- **Parsing:** PyMuPDF, unstructured, LlamaParse, Docling
- **Orchestration:** LangGraph (agentic RAG), Temporal (workflows)

---

## 10. KEY FORMULAS
- Cosine similarity: `(a·b)/(‖a‖‖b‖)`
- TF-IDF: `tf(t,d) · log(N/df(t))`
- BM25 score (idea): `Σ IDF(qᵢ) · (tf·(k₁+1)) / (tf + k₁·(1 − b + b·|d|/avgdl))`
- RRF: `score(d) = Σ 1/(k + rank_i(d))`
- MMR: `λ·sim(q,d) − (1−λ)·max sim(d,d_selected)`
- Recall@k: `relevant retrieved in top-k / total relevant`
- MRR: `mean(1/rank of first relevant result)`

---

## 11. COMMON MISTAKES
1. Tiny chunks with zero overlap -> broken sentences.
2. Using different embedding models for index and query.
3. Not normalizing embeddings before cosine/dot.
4. Embedding giant documents (no chunking) -> diluted vectors.
5. Retrieving k=20 with no rerank -> noisy prompt, higher cost.
6. No citations -> cannot verify, user trust drops.
7. Evaluating only "does the answer look nice" instead of a golden set.
8. Ignoring access control in multi-user RAG.
9. Indexing stale documents.
10. Adding RAG when the model already knows the answer or a single prompt suffices.

---

## 12. SELF-TEST
1. Draw the indexing and query pipelines of RAG from memory.
2. Why overlap chunks? What happens with chunk_size=10 vs 500?
3. Difference between dense retrieval, BM25, and hybrid search? When use each?
4. Explain HNSW in one paragraph (graph, `M`, `efSearch`).
5. What are MMR and reranking solving?
6. How do you evaluate retrieval separately from generation?
7. Name 5 failure modes of a RAG chatbot and a fix for each.
8. When would you fine-tune instead of RAG?
9. What is prompt injection in RAG and 3 defenses?
10. Cosine vs dot product: why normalize?

## 13. MASTERY CHECKLIST
- [ ] I can build a RAG pipeline from scratch (chunk → embed → search → prompt → answer)
- [ ] I can explain and implement cosine similarity search + top-k
- [ ] I can explain chunking strategies and pick sizes with reasons
- [ ] I can explain dense/sparse/hybrid retrieval and reranking
- [ ] I can build and run a retrieval evaluation on a golden set
- [ ] I can list production guardrails, privacy and cost techniques
- [ ] I can explain RAG vs fine-tuning vs long context
- [ ] I completed all "Your Turn" tasks in `rag_chatbot.py`
