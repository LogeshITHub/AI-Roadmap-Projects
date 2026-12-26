# Project 05 - REFERENCES: Concept-by-Concept (NLP & Transformers)

> **எப்படி use பண்றது:** `STUDY_GUIDE.md`-ல இருக்கிற ஒவ்வொரு concept / algorithm / technique-க்கும் கீழே verified reference link கொடுத்திருக்கேன்.
> Concept படிங்க -> linked notebook/docs-ல example பாருங்க -> `attention_from_scratch.py` / `mini_gpt.py` / `hf_sentiment.py`-ல code பண்ணுங்க -> Study Guide checklist tick.

---

## 1. CONCEPT-BY-CONCEPT REFERENCES

### 1.1 Text Preprocessing & Tokenization (Study Guide section 2)

| Concept / Technique | Code / GitHub | Docs / course |
|---|---|---|
| Normalization, token, word-level vs character-level vs **subword** tokenization | [rasbt/LLMs-from-scratch](https://github.com/rasbt/LLMs-from-scratch), [huggingface/tokenizers](https://github.com/huggingface/tokenizers) | [HF Tokenizer summary](https://huggingface.co/docs/transformers/tokenizer_summary), [HF LLM Course](https://huggingface.co/learn/llm-course) |
| **BPE** (merge frequent pairs), WordPiece, SentencePiece / Unigram | [karpathy/minbpe](https://github.com/karpathy/minbpe), [huggingface/tokenizers](https://github.com/huggingface/tokenizers) | [HF Tokenizer summary](https://huggingface.co/docs/transformers/tokenizer_summary), [HF LLM Course - Tokenizers](https://huggingface.co/learn/llm-course/chapter1/1) |
| Vocabulary size, special tokens (`[CLS]`, `[SEP]`, `[PAD]`, `[UNK]`, BOS/EOS) | [rasbt/LLMs-from-scratch](https://github.com/rasbt/LLMs-from-scratch) | [HF Tokenizer summary](https://huggingface.co/docs/transformers/tokenizer_summary), [HF Transformers docs](https://huggingface.co/docs/transformers) |
| Padding, truncation, attention mask | `hf_sentiment.py` in this folder | [HF Transformers docs](https://huggingface.co/docs/transformers), [HF LLM Course](https://huggingface.co/learn/llm-course) |
| Stemming vs lemmatization, stop words, n-grams | [huggingface/course](https://github.com/huggingface/course) | [HF LLM Course](https://huggingface.co/learn/llm-course), [scikit-learn Feature extraction](https://scikit-learn.org/stable/modules/feature_extraction.html) |

### 1.2 Classical Text Representations (Study Guide section 3)

| Technique | Code / GitHub | Docs / course / blog |
|---|---|---|
| Bag-of-Words, **TF-IDF**, n-grams + TF-IDF | [huggingface/course](https://github.com/huggingface/course), [scikit-learn/scikit-learn](https://github.com/scikit-learn/scikit-learn) | [scikit-learn Feature extraction (text)](https://scikit-learn.org/stable/modules/feature_extraction.html), [HF LLM Course](https://huggingface.co/learn/llm-course) |
| **Word2Vec** (CBOW, Skip-gram, negative sampling), GloVe, FastText | [piskvorky/gensim](https://github.com/piskvorky/gensim) | [Illustrated Word2Vec (Jay Alammar)](https://jalammar.github.io/illustrated-word2vec/), [HF LLM Course](https://huggingface.co/learn/llm-course) |
| Contextual embeddings (BERT/GPT) vs static embeddings | [huggingface/transformers](https://github.com/huggingface/transformers), [rasbt/LLMs-from-scratch](https://github.com/rasbt/LLMs-from-scratch) | [HF Transformers docs](https://huggingface.co/docs/transformers), [HF LLM Course](https://huggingface.co/learn/llm-course) |
| Sentence embeddings (Sentence-BERT, MiniLM, mean pooling) | [huggingface/sentence-transformers](https://github.com/huggingface/sentence-transformers) | [Sentence-Transformers docs](https://www.sbert.net), [HF LLM Course](https://huggingface.co/learn/llm-course) |

### 1.3 Attention (Study Guide section 4)

| Concept / Algorithm | Code / GitHub | Docs / paper / visual |
|---|---|---|
| Query, Key, Value; self-attention vs cross-attention | `attention_from_scratch.py` in this folder, [hyunwoongko/transformer](https://github.com/hyunwoongko/transformer) | [The Illustrated Transformer (Jay Alammar)](https://jalammar.github.io/illustrated-transformer/), [Attention Is All You Need](https://arxiv.org/abs/1706.03762) |
| **Scaled dot-product attention** `softmax(QKᵀ/√d_k)V`; why scale by `√d_k` | `attention_from_scratch.py`, [rasbt/LLMs-from-scratch](https://github.com/rasbt/LLMs-from-scratch) | [Attention Is All You Need](https://arxiv.org/abs/1706.03762), [The Illustrated Transformer](https://jalammar.github.io/illustrated-transformer/) |
| Causal mask (`-inf` before softmax) + padding mask | [karpathy/nanoGPT](https://github.com/karpathy/nanoGPT), [karpathy/nn-zero-to-hero](https://github.com/karpathy/nn-zero-to-hero) | [Karpathy - Zero to Hero](https://karpathy.ai/zero-to-hero.html), [Attention Is All You Need](https://arxiv.org/abs/1706.03762) |
| **Multi-head attention** (parallel heads, concat, `W_O`) | `attention_from_scratch.py`, [karpathy/minGPT](https://github.com/karpathy/minGPT), [rasbt/LLMs-from-scratch](https://github.com/rasbt/LLMs-from-scratch) | [The Illustrated Transformer](https://jalammar.github.io/illustrated-transformer/), [Attention Is All You Need](https://arxiv.org/abs/1706.03762) |
| Complexity `O(T²·d)`, FlashAttention (memory-efficient attention) | [huggingface/transformers](https://github.com/huggingface/transformers), [karpathy/nanoGPT](https://github.com/karpathy/nanoGPT) | [HF Transformers docs](https://huggingface.co/docs/transformers), [HF LLM Course](https://huggingface.co/learn/llm-course) |
| Attention visualization / interpretability (attention != explanation) | [jessevig/bertviz](https://github.com/jessevig/bertviz) | [BertViz repo](https://github.com/jessevig/bertviz) |

### 1.4 Transformer Architecture (Study Guide section 5)

| Component | Code / GitHub | Docs / paper / blog |
|---|---|---|
| Token embedding | `mini_gpt.py` in this folder, [karpathy/nanoGPT](https://github.com/karpathy/nanoGPT) | [The Illustrated GPT-2](https://jalammar.github.io/illustrated-gpt2/), [Attention Is All You Need](https://arxiv.org/abs/1706.03762) |
| Positional encoding: sinusoidal, learned, RoPE / ALiBi (relative) | [karpathy/minGPT](https://github.com/karpathy/minGPT), [rasbt/LLMs-from-scratch](https://github.com/rasbt/LLMs-from-scratch) | [The Illustrated Transformer](https://jalammar.github.io/illustrated-transformer/), [Attention Is All You Need](https://arxiv.org/abs/1706.03762) |
| Multi-head self-attention layer | [hyunwoongko/transformer](https://github.com/hyunwoongko/transformer) | [The Illustrated Transformer](https://jalammar.github.io/illustrated-transformer/) |
| Feed-forward network (FFN/MLP, expand 4x), residual connection, LayerNorm/RMSNorm, dropout | [karpathy/nanoGPT](https://github.com/karpathy/nanoGPT), [rasbt/LLMs-from-scratch](https://github.com/rasbt/LLMs-from-scratch) | [The Illustrated GPT-2](https://jalammar.github.io/illustrated-gpt2/), [HF Transformers docs](https://huggingface.co/docs/transformers) |
| Output head / `lm_head`, weight tying, parameter counting | [karpathy/nanoGPT](https://github.com/karpathy/nanoGPT), [karpathy/minGPT](https://github.com/karpathy/minGPT) | [The Illustrated GPT-2](https://jalammar.github.io/illustrated-gpt2/), [HF Transformers docs](https://huggingface.co/docs/transformers) |
| **Encoder-only (BERT)** - MLM + NSP | [huggingface/transformers](https://github.com/huggingface/transformers), [NielsRogge/Transformers-Tutorials](https://github.com/NielsRogge/Transformers-Tutorials) | [BERT paper](https://arxiv.org/abs/1810.04805), [HF LLM Course](https://huggingface.co/learn/llm-course) |
| **Decoder-only (GPT/LLaMA)** - causal LM | [karpathy/nanoGPT](https://github.com/karpathy/nanoGPT), [karpathy/minGPT](https://github.com/karpathy/minGPT) | [GPT-3 paper](https://arxiv.org/abs/2005.14165), [The Illustrated GPT-2](https://jalammar.github.io/illustrated-gpt2/) |
| **Encoder-decoder (T5/BART)** - span corruption / denoising | [NielsRogge/Transformers-Tutorials](https://github.com/NielsRogge/Transformers-Tutorials), [huggingface/transformers](https://github.com/huggingface/transformers) | [T5 paper](https://arxiv.org/abs/1910.10683), [HF LLM Course](https://huggingface.co/learn/llm-course) |

### 1.5 LLM Concepts (Study Guide section 6)

| Term / Technique | Code / GitHub | Docs / course / paper |
|---|---|---|
| Pretraining (next-token prediction), autoregressive generation, in-context learning (zero/one/few-shot) | [karpathy/nanoGPT](https://github.com/karpathy/nanoGPT), [rasbt/LLMs-from-scratch](https://github.com/rasbt/LLMs-from-scratch) | [HF LLM Course](https://huggingface.co/learn/llm-course), [GPT-3 paper](https://arxiv.org/abs/2005.14165) |
| Instruction tuning (SFT), RLHF/DPO (also see Project 10) | [huggingface/trl](https://github.com/huggingface/trl) | [HF TRL docs](https://huggingface.co/docs/trl/index), [HF LLM Course](https://huggingface.co/learn/llm-course) |
| Chain-of-thought (CoT) prompting | [dair-ai/Prompt-Engineering-Guide](https://github.com/dair-ai/Prompt-Engineering-Guide) | [Prompt Engineering Guide](https://www.promptingguide.ai), [Learn Prompting](https://learnprompting.org) |
| Decoding: greedy, beam search, temperature, top-k, top-p, `max_new_tokens` | [huggingface/transformers](https://github.com/huggingface/transformers) | [HF Text generation docs](https://huggingface.co/docs/transformers/main_classes/text_generation), [HF LLM Course](https://huggingface.co/learn/llm-course) |
| KV cache (fast generation), context window, token cost | [karpathy/nanoGPT](https://github.com/karpathy/nanoGPT) | [HF Text generation docs](https://huggingface.co/docs/transformers/main_classes/text_generation), [HF LLM Course](https://huggingface.co/learn/llm-course) |
| Hallucination, catastrophic forgetting | [mlabonne/llm-course](https://github.com/mlabonne/llm-course), [rasbt/LLMs-from-scratch](https://github.com/rasbt/LLMs-from-scratch) | [HF LLM Course](https://huggingface.co/learn/llm-course), [Prompt Engineering Guide](https://www.promptingguide.ai) |
| Fine-tuning full vs **PEFT / LoRA / QLoRA**, prefix tuning | [huggingface/peft](https://github.com/huggingface/peft) | [LoRA paper](https://arxiv.org/abs/2106.09685), [PEFT docs](https://huggingface.co/docs/peft/index), [HF LLM Course](https://huggingface.co/learn/llm-course) |
| Quantization, distillation, MoE (Mixture of Experts), perplexity | [mlabonne/llm-course](https://github.com/mlabonne/llm-course) | [HF LLM Course](https://huggingface.co/learn/llm-course), [HF Transformers docs](https://huggingface.co/docs/transformers) |

### 1.6 NLP Tasks, Models & Metrics (Study Guide section 7)

| Task | Code / GitHub | Docs / metrics |
|---|---|---|
| Text classification / sentiment | `hf_sentiment.py` in this folder, [huggingface/course](https://github.com/huggingface/course) | [HF LLM Course](https://huggingface.co/learn/llm-course), [scikit-learn Model evaluation](https://scikit-learn.org/stable/modules/model_evaluation.html) |
| Named Entity Recognition (NER), extractive QA, summarization, translation | [NielsRogge/Transformers-Tutorials](https://github.com/NielsRogge/Transformers-Tutorials), [huggingface/notebooks](https://github.com/huggingface/notebooks) | [HF Transformers docs](https://huggingface.co/docs/transformers), [HF Evaluate docs](https://huggingface.co/docs/evaluate/index) |
| Generative QA / chat | **Project 06** (`rag_chatbot.py`) | [HF LLM Course](https://huggingface.co/learn/llm-course), [Prompt Engineering Guide](https://www.promptingguide.ai) |
| Semantic similarity / sentence embeddings | [huggingface/sentence-transformers](https://github.com/huggingface/sentence-transformers) | [Sentence-Transformers docs](https://www.sbert.net), [HF Evaluate docs](https://huggingface.co/docs/evaluate/index) |
| Topic modeling (LDA/BERTopic), text generation | [huggingface/notebooks](https://github.com/huggingface/notebooks), [piskvorky/gensim](https://github.com/piskvorky/gensim) | [HF LLM Course](https://huggingface.co/learn/llm-course), [HF Evaluate docs](https://huggingface.co/docs/evaluate/index) |
| Metrics: accuracy/F1, exact match, ROUGE, BLEU, chrF, perplexity, cosine similarity | [huggingface/evaluate](https://github.com/huggingface/evaluate) | [HF Evaluate docs](https://huggingface.co/docs/evaluate/index), [HF LLM Course](https://huggingface.co/learn/llm-course) |

### 1.7 Hugging Face Techniques (Study Guide section 8)

| API / Tool | Code / GitHub | Docs / course |
|---|---|---|
| `pipeline(...)` one-line inference | `hf_sentiment.py` in this folder | [HF Transformers docs](https://huggingface.co/docs/transformers), [HF LLM Course](https://huggingface.co/learn/llm-course) |
| `AutoTokenizer`, `AutoModel*`, `model.generate(...)` | [huggingface/transformers](https://github.com/huggingface/transformers), [huggingface/notebooks](https://github.com/huggingface/notebooks) | [HF Transformers docs](https://huggingface.co/docs/transformers), [HF Text generation docs](https://huggingface.co/docs/transformers/main_classes/text_generation) |
| `datasets` library (load, `map`, `filter`, streaming) | [huggingface/datasets](https://github.com/huggingface/datasets) | [HF Datasets docs](https://huggingface.co/docs/datasets/index), [HF LLM Course](https://huggingface.co/learn/llm-course) |
| `Trainer` + `TrainingArguments` | [huggingface/course](https://github.com/huggingface/course) | [HF Transformers docs](https://huggingface.co/docs/transformers), [HF LLM Course](https://huggingface.co/learn/llm-course) |
| `sentence-transformers` embeddings | [huggingface/sentence-transformers](https://github.com/huggingface/sentence-transformers) | [Sentence-Transformers docs](https://www.sbert.net) |
| `accelerate` / `peft` (multi-GPU, LoRA fine-tuning) | [huggingface/accelerate](https://github.com/huggingface/accelerate), [huggingface/peft](https://github.com/huggingface/peft) | [PEFT docs](https://huggingface.co/docs/peft/index), [Accelerate docs](https://huggingface.co/docs/accelerate/index) |
| Practical fine-tuning recipes (BERT, ViT, T5, ViLT) | [NielsRogge/Transformers-Tutorials](https://github.com/NielsRogge/Transformers-Tutorials) | [HF LLM Course](https://huggingface.co/learn/llm-course) |

### 1.8 Key Formulas, Common Mistakes, Self-test (Study Guide sections 9-11)

| Need | Reference |
|---|---|
| Attention, multi-head, sinusoidal PE, TF-IDF, perplexity, BLEU/ROUGE formulas | [Attention Is All You Need](https://arxiv.org/abs/1706.03762), [rasbt/LLMs-from-scratch](https://github.com/rasbt/LLMs-from-scratch), [The Illustrated Transformer](https://jalammar.github.io/illustrated-transformer/) |
| Common mistakes (double softmax, missing mask, no causal mask, tokenizer mismatch) | [HF Transformers docs](https://huggingface.co/docs/transformers), [karpathy/nanoGPT](https://github.com/karpathy/nanoGPT), [HF LLM Course](https://huggingface.co/learn/llm-course) |
| Self-test answers (scaling, causal mask, BERT vs GPT vs T5, LoRA) | [HF LLM Course](https://huggingface.co/learn/llm-course), [rasbt/LLMs-from-scratch](https://github.com/rasbt/LLMs-from-scratch), [jalammar.github.io](https://jalammar.github.io/illustrated-transformer/) |

---

## 2. WHOLE-PROJECT GITHUB REPOS (Beginner -> Intermediate -> Advanced)

| Level | Repo | என்ன படிக்கணும் |
|---|---|---|
| Beginner | [rasbt/LLMs-from-scratch](https://github.com/rasbt/LLMs-from-scratch) | Build a GPT-like LLM step by step: tokenizer, embeddings, attention, GPT, training |
| Beginner | [karpathy/minGPT](https://github.com/karpathy/minGPT) | Compact GPT implementation: readable attention + blocks |
| Beginner | [karpathy/nn-zero-to-hero](https://github.com/karpathy/nn-zero-to-hero) | "Let's build GPT: from scratch" lecture notebook |
| Beginner | [huggingface/course](https://github.com/huggingface/course) | Official HF NLP course: pipeline, tokenizers, fine-tuning, datasets, sharing |
| Intermediate | [karpathy/nanoGPT](https://github.com/karpathy/nanoGPT) | Minimal GPT training repo: clean `train.py`, efficient attention, sampling |
| Intermediate | [hyunwoongko/transformer](https://github.com/hyunwoongko/transformer) | Transformer from scratch in PyTorch: encoder/decoder, PE, multi-head attention |
| Intermediate | [huggingface/tokenizers](https://github.com/huggingface/tokenizers) | Fast tokenizers library (BPE/WordPiece/Unigram) |
| Intermediate | [NielsRogge/Transformers-Tutorials](https://github.com/NielsRogge/Transformers-Tutorials) | HF model notebooks: BERT, ViT, T5, ViLT, fine-tuning recipes |
| Intermediate | [jessevig/bertviz](https://github.com/jessevig/bertviz) | Attention visualizer: see real attention heads in BERT/GPT-2 |
| Advanced | [huggingface/transformers](https://github.com/huggingface/transformers) | Official library: `src/transformers/models/` model code, `examples/` |
| Advanced | [mlabonne/llm-course](https://github.com/mlabonne/llm-course) | LLM engineer roadmap + notebooks: attention -> fine-tuning, RAG, deployment |
| Advanced | [karpathy/minbpe](https://github.com/karpathy/minbpe) | Build BPE tokenizer from scratch |
| Advanced | [huggingface/peft](https://github.com/huggingface/peft) | LoRA / PEFT fine-tuning implementations |

---

## 3. OTHER SOURCES

- **Hugging Face LLM Course (free):** https://huggingface.co/learn/llm-course (first chapter: https://huggingface.co/learn/llm-course/chapter1/1)
- **HF docs:** [Transformers](https://huggingface.co/docs/transformers) | [Text generation](https://huggingface.co/docs/transformers/main_classes/text_generation) | [Tokenizers summary](https://huggingface.co/docs/transformers/tokenizer_summary) | [Datasets](https://huggingface.co/docs/datasets/index) | [Evaluate](https://huggingface.co/docs/evaluate/index) | [PEFT](https://huggingface.co/docs/peft/index) | [Accelerate](https://huggingface.co/docs/accelerate/index)
- **Papers:** [Attention Is All You Need](https://arxiv.org/abs/1706.03762) | [BERT](https://arxiv.org/abs/1810.04805) | [GPT-3](https://arxiv.org/abs/2005.14165) | [T5](https://arxiv.org/abs/1910.10683) | [LoRA](https://arxiv.org/abs/2106.09685)
- **Visual explanations:** [The Illustrated Transformer](https://jalammar.github.io/illustrated-transformer/) | [Illustrated GPT-2](https://jalammar.github.io/illustrated-gpt2/) | [Illustrated Word2Vec](https://jalammar.github.io/illustrated-word2vec/)
- **YouTube:** Andrej Karpathy - https://www.youtube.com/@AndrejKarpathy | **Karpathy Zero to Hero:** https://karpathy.ai/zero-to-hero.html
- **Book:** *Build a Large Language Model (From Scratch)* - Sebastian Raschka (repo above)
- **Sentence-Transformers docs:** https://www.sbert.net

---

## 4. WHAT TO LOOK FOR IN REFERENCE CODE
1. Shapes at every step: `(batch, seq_len, d_model)` -> `(batch, heads, seq_len, head_dim)`.
2. Causal mask creation (`torch.tril`) and `-inf` masking before softmax.
3. Residual connections + LayerNorm placement (pre-norm vs post-norm).
4. Weight tying (token embedding <-> lm_head) and parameter counts.
5. How sampling temperature / top-k / top-p changes generated text.
6. Tokenizer <-> model pairing (always load from the same checkpoint).

## 5. FIND MORE YOURSELF
- GitHub search: `transformer from scratch pytorch`, `gpt from scratch`, `attention visualization`, `bpe tokenizer from scratch`
- Hugging Face Spaces: search "attention visualization", "next token prediction"
