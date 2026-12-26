# Project 05 - Attention Lab + Mini GPT + Hugging Face Sentiment

> Visual overview: **[FLOWCHART.png](FLOWCHART.png)** (whole topic in one image) | Full study material: **[STUDY_GUIDE.md](STUDY_GUIDE.md)** (all concepts, algorithms, techniques) | Concept-by-concept references & reference projects: **[REFERENCES.md](REFERENCES.md)**

**Goal:** See how modern NLP works from the inside out: tokenization -> embeddings -> self-attention -> a full tiny GPT -> a real pretrained Hugging Face model.

## Concepts covered
### Part 1 - `attention_from_scratch.py` (NumPy)
- Tokenization (word -> integer IDs), vocabulary, special tokens (`<pad>`, `<unk>`)
- Token embeddings (lookup table)
- Positional encoding (sinusoidal formula)
- **Scaled dot-product attention**: `softmax(QK^T / sqrt(d_k)) V`
- Softmax (numerically stable implementation)
- **Causal mask** (a token cannot attend to future tokens)
- **Multi-head attention**: split into heads, attend per head, concat, output projection
- Shape tracking at every step

### Part 2 - `mini_gpt.py` (PyTorch, character-level GPT)
- Character tokenizer, train/val split, batching (`get_batch`)
- Token embedding + position embedding
- Single attention head -> multi-head attention -> feed-forward -> **Transformer block with residual connections + LayerNorm**
- Causal self-attention, cross-entropy loss, AdamW
- Autoregressive **generation** (sample next token, append, repeat)
- Watching loss go down during training

### Part 3 - `hf_sentiment.py` (Hugging Face)
- `pipeline("sentiment-analysis")` inference
- Pretrained tokenizer: subword tokenization (`convert_ids_to_tokens`)
- Using real pretrained models instead of training from zero

## Files
- `attention_from_scratch.py` - NumPy only, no installs needed except numpy
- `mini_gpt.py` - PyTorch
- `hf_sentiment.py` - transformers (first run downloads a small model)
- `requirements.txt`

## How to run
```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt

python attention_from_scratch.py
python mini_gpt.py --steps 600
python hf_sentiment.py
```

## Your Turn
1. In `attention_from_scratch.py`, set `causal=False` and print the attention matrix - see token 0 attending to later tokens.
2. Change `d_model` from 8 to 16 and `num_heads` from 2 to 4. Check shapes.
3. In `mini_gpt.py`, change `n_embd`, `n_head`, `n_layer` and compare the loss.
4. Train `mini_gpt.py` for 2000 steps and print 300 characters. Is it readable?
5. In `hf_sentiment.py`, test sarcastic sentences and note where the model fails.

## Interview questions
- Why divide `QK^T` by `sqrt(d_k)`?
- Why do we need positional encoding? Doesn't attention already know order?
- What is the difference between self-attention, cross-attention and causal attention?
- What is a subword tokenizer (BPE/WordPiece) and why use it?
- GPT is called "autoregressive" - what does that mean?
