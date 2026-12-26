# Project 05 - STUDY GUIDE: All Concepts, Algorithms & Techniques
### NLP, Attention, Transformers, LLMs & Hugging Face

> Companions: `README.md`, `REFERENCES.md`, `attention_from_scratch.py`, `mini_gpt.py`, `hf_sentiment.py`.

---

## 1. CONCEPT MAP
```
NLP
 ├── Preprocessing: normalization, tokenization (word/char/subword), stemming, lemmatization
 ├── Classical: Bag-of-Words, TF-IDF, n-grams, Word2Vec, GloVe, FastText
 ├── Sequence models: RNN, LSTM, GRU, seq2seq (before transformers)
 ├── Attention: Q/K/V, scaled dot-product, causal & padding masks, multi-head, cross-attention
 ├── Transformer: encoder (BERT), decoder (GPT), encoder-decoder (T5/BART); FFN, residual, norms
 ├── LLM lifecycle: pretraining -> SFT -> RLHF/DPO (P10); prompting, in-context learning
 ├── Decoding: greedy, beam, temperature, top-k, top-p
 ├── Tasks & metrics: classification, NER, QA, summarization, translation; F1, BLEU, ROUGE, perplexity
 └── Hugging Face: pipeline, AutoTokenizer, AutoModel, datasets, Trainer
```

---

## 2. TEXT PREPROCESSING & TOKENIZATION
| Concept | What to know |
|---|---|
| Normalization | lowercase, unicode normalization, remove extra whitespace/HTML |
| Token | smallest unit the model sees (word / subword / character) |
| Word-level tokenizer | simple but huge vocab + OOV problem |
| Character-level | tiny vocab, long sequences, weaker semantics |
| **Subword tokenization** | balance: frequent words stay whole, rare words split |
| BPE (Byte Pair Encoding) | merge most frequent byte/char pairs repeatedly (GPT-2, RoBERTa, GPT) |
| WordPiece | merges by likelihood (BERT) |
| SentencePiece / Unigram | language-independent, works on raw text (T5, LLaMA, multilingual) |
| Vocabulary / vocab size | number of token IDs; larger = shorter sequences but bigger embedding matrix |
| Special tokens | `[CLS]`, `[SEP]`, `[PAD]`, `[UNK]`, `<bos>`, `<eos>` |
| Padding & truncation | same-length batches; `max_length`, `truncation=True`, `padding=True` |
| Attention mask | 1 = real token, 0 = padding (ignored by attention) |
| Stemming vs lemmatization | crude suffix cutting (Porter) vs dictionary-based base form (lemma) |
| Stop words | frequent words; remove for classic ML, keep for transformers |
| n-grams | contiguous n tokens; captures local order in BoW/TF-IDF |

---

## 3. CLASSICAL TEXT REPRESENTATIONS
| Technique | Formula / idea | Notes |
|---|---|---|
| Bag-of-Words | count words, ignore order | sparse, loses order/semantics |
| **TF-IDF** | `TF(t,d) · log(N/df(t))` (sklearn smooths) | weights rare informative words; great baseline |
| n-grams + TF-IDF | unigrams + bigrams | captures short phrases |
| **Word2Vec** | CBOW (predict center from context) / Skip-gram (predict context from center); negative sampling | dense static word vectors; analogies `king−man+woman≈queen` |
| GloVe | global co-occurrence factorization | static embeddings |
| FastText | subword n-gram embeddings | handles OOV/morphology |
| Contextual embeddings | vector depends on sentence (BERT, GPT, MiniLM) | modern default; used in RAG |
| Sentence embeddings | one vector per sentence (Mean pooling / Sentence-BERT) | semantic search, clustering |

**Static vs contextual:** Word2Vec gives one vector per word forever; BERT/GPT gives a different vector per context ("bank" in river vs money).

---

## 4. ATTENTION
| Concept | Formula / explanation |
|---|---|
| Query, Key, Value | Q = what I'm looking for, K = what I offer, V = content I pass |
| Scaled dot-product | `Attention(Q,K,V) = softmax(QKᵀ/√d_k) V` |
| Why scale by √d_k | keeps scores from growing with dimension -> stable softmax gradients |
| Softmax | turns scores into weights summing to 1 |
| **Causal mask** | mask future positions with `−∞` before softmax (decoder / GPT) |
| Padding mask | hide pad tokens |
| **Multi-head** | run h attention heads in parallel (different subspaces), concat, output projection `W_O` |
| Cross-attention | Q from decoder, K/V from encoder (translation, text-to-image conditioning) |
| Self-attention | Q, K, V all from same sequence |
| Complexity | `O(T²·d)` in sequence length -> quadratic cost; FlashAttention makes it memory-efficient |
| Attention weights | interpretable-ish (attention ≠ explanation) |

---

## 5. TRANSFORMER ARCHITECTURE
| Component | Role |
|---|---|
| Token embedding | token ID -> vector (`nn.Embedding`) |
| Positional encoding | inject order: sinusoidal (fixed), learned, RoPE/ALiBi (relative, modern LLMs) |
| Multi-head self-attention | mixes information across tokens |
| Feed-forward network (FFN/MLP) | `Linear -> activation -> Linear`, expands 4× then back; per-token transform |
| Residual connection | `x + sublayer(x)` -> gradient flow |
| LayerNorm / RMSNorm | stabilizes training (pre-norm in modern transformers) |
| Dropout | regularization |
| Output head / lm_head | hidden -> logits over vocabulary |
| Weight tying | share token embedding & output projection weights (saves params) |

### Three architecture families
| Family | Models | Pretraining objective | Good at |
|---|---|---|---|
| Encoder-only | BERT, RoBERTa, DistilBERT | masked language modeling (MLM) + NSP | classification, NER, embeddings, retrieval |
| Decoder-only | GPT, LLaMA, Mistral, Qwen | causal LM (next token) | generation, chat, few-shot, agents |
| Encoder–decoder | T5, BART, mT5 | span corruption / denoising | translation, summarization, seq2seq |

---

## 6. LLM CONCEPTS (KNOW THESE WORDS)
| Term | Meaning |
|---|---|
| Pretraining | next-token prediction on huge corpora -> base model |
| Token / context window | unit of text / max tokens the model can attend to |
| Autoregressive | generates one token at a time, feeding output back as input |
| Instruction tuning (SFT) | fine-tune on instruction-response pairs |
| RLHF / DPO | align to human preferences (Project 10) |
| In-context learning | zero-shot / one-shot / few-shot examples in the prompt |
| Chain-of-thought (CoT) | "think step by step" improves reasoning |
| Temperature | sampling randomness (0 = deterministic, >1 = more random) |
| Top-k / Top-p (nucleus) | restrict sampling to k tokens / cumulative prob p |
| Greedy vs beam search | highest prob token vs keep B beams |
| KV cache | store past keys/values to speed up generation |
| Hallucination | fluent but wrong/unsupported output |
| Fine-tuning (full / PEFT) | update all weights / small adapters (LoRA, QLoRA, prefix tuning) |
| Catastrophic forgetting | fine-tuning erases general ability |
| Quantization | lower precision weights (int8/int4) to save memory |
| Distillation | small student model learns from big teacher |
| MoE (Mixture of Experts) | route tokens to subset of experts (e.g., Mixtral, DeepSeek) |
| Perplexity | `exp(avg cross-entropy)`; lower = better LM |
| Token cost | price per input/output token in APIs |

---

## 7. NLP TASKS + TYPICAL MODELS + METRICS
| Task | Example model | Metric |
|---|---|---|
| Text classification / sentiment | TF-IDF+LR, BERT, DistilBERT | accuracy, F1 |
| Named Entity Recognition (NER) | BERT token classification, spaCy | entity-level F1 |
| Extractive QA | BERT (SQuAD) | Exact Match, F1 |
| Generative QA / chat | GPT-style | human eval, faithfulness, ROUGE-ish |
| Summarization | T5/BART/GPT | ROUGE, BLEU, human eval |
| Translation | T5 / NMT enc-dec | BLEU, chrF |
| Semantic similarity | Sentence-BERT, MiniLM | cosine similarity, Spearman on STS |
| Topic modeling | LDA (classic), BERTopic | coherence, human inspection |
| Text generation | GPT | perplexity, human eval |

---

## 8. HUGGING FACE TECHNIQUES
| API | Purpose |
|---|---|
| `pipeline("sentiment-analysis")` | 1-line inference for common tasks |
| `AutoTokenizer.from_pretrained(...)` | `tokenizer(text, return_tensors="pt", padding, truncation)` |
| `AutoModel` / `AutoModelForSequenceClassification` / `AutoModelForCausalLM` | load model classes |
| `model.generate(...)` | text generation (max_new_tokens, temperature, top_p, do_sample) |
| `datasets` library | load/process datasets (`map`, `filter`), streaming |
| `Trainer` + `TrainingArguments` | training loop abstraction |
| `sentence-transformers` | embeddings for search/clustering |
| `accelerate` / `peft` | multi-GPU / LoRA fine-tuning |
| Hub | pretrained models, datasets, spaces |

**LoRA concept:** freeze original weights, train low-rank matrices `ΔW = BA` (rank ≪ d) -> ~100× fewer trainable params.

---

## 9. KEY FORMULAS
- Attention: `softmax(QKᵀ/√d_k)V`
- Multi-head: `head_i = Attention(XW_i^Q, XW_i^K, XW_i^V)`; `MultiHead = Concat(head_1..head_h)W_O`
- Sinusoidal PE: `PE(pos,2i)=sin(pos/10000^{2i/d})`, `PE(pos,2i+1)=cos(...)`
- TF-IDF: `tf(t,d) · idf(t)`, `idf = log(N/df)`
- Cross-entropy / perplexity: `PPL = exp(−(1/N)Σ log p(token))`
- BLEU / ROUGE: n-gram overlap between prediction and reference
- Softmax temperature: `softmax(z/T)`

---

## 10. COMMON MISTAKES
1. Applying softmax twice (model already outputs logits).
2. Forgetting attention mask / padding tokens in loss.
3. Feeding future tokens (no causal mask) in a decoder.
4. Not matching tokenizer with model (always same checkpoint).
5. Using static word vectors when contextual embeddings are needed.
6. Positional encoding confusion: transformers have no built-in order.
7. Scaling attention without `√d_k` -> unstable training.
8. Evaluating generation with accuracy (use task-specific metrics / human eval).
9. Using test data for fine-tuning or prompt tuning.

---

## 11. SELF-TEST
1. Why is `√d_k` scaling needed? What happens without it?
2. Explain the causal mask with a 3-token example.
3. What is the difference between self-attention and cross-attention?
4. Compare BERT, GPT, and T5: objective, architecture, best tasks.
5. Why do subword tokenizers exist? What is BPE?
6. How does TF-IDF weight words and why does it help classification?
7. What is the difference between Word2Vec and BERT embeddings?
8. What do temperature, top-k, top-p each control in generation?
9. What is a KV cache and why is it needed?
10. Explain LoRA in two lines.

## 12. MASTERY CHECKLIST
- [ ] I can implement tokenizer + embeddings + positional encoding + attention in NumPy
- [ ] I can derive scaled dot-product attention and explain every symbol
- [ ] I can build a small GPT in PyTorch (embedding, blocks, LM head, generate)
- [ ] I can explain BERT vs GPT vs T5 objectives and use cases
- [ ] I can use HF pipeline, tokenizer and a pretrained model
- [ ] I can explain subword tokenization (BPE/WordPiece), TF-IDF, Word2Vec
- [ ] I can explain LoRA / PEFT and when to fine-tune vs prompt vs RAG
- [ ] I completed all "Your Turn" tasks
