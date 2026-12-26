"""Project 05 (Part 1) - Attention from Scratch (NumPy)
====================================================
Covers: tokenization, embeddings, positional encoding, softmax,
scaled dot-product attention, causal mask, multi-head attention.

Run: python attention_from_scratch.py
"""

import numpy as np


# ------------------------------------------------------------
# 1. TOKENIZATION (word level)
# ------------------------------------------------------------
class SimpleTokenizer:
    """Maps words to integer IDs and back."""

    def __init__(self):
        self.vocab = {"<pad>": 0, "<unk>": 1}
        self.inv = {0: "<pad>", 1: "<unk>"}

    def build(self, text: str):
        words = text.lower().split()
        for w in sorted(set(words)):
            if w not in self.vocab:
                idx = len(self.vocab)
                self.vocab[w] = idx
                self.inv[idx] = w
        return self

    def encode(self, text: str):
        return [self.vocab.get(w, 1) for w in text.lower().split()]

    def decode(self, ids):
        return " ".join(self.inv.get(i, "<unk>") for i in ids)

    @property
    def size(self):
        return len(self.vocab)


# ------------------------------------------------------------
# 2. SOFTMAX + ATTENTION
# ------------------------------------------------------------
def softmax(x, axis=-1):
    """Numerically stable softmax: subtract max before exp."""
    x = x - np.max(x, axis=axis, keepdims=True)
    exp = np.exp(x)
    return exp / np.sum(exp, axis=axis, keepdims=True)


def scaled_dot_product_attention(Q, K, V, mask=None):
    """Attention(Q,K,V) = softmax(Q K^T / sqrt(d_k)) V
    Q, K, V shape: (seq_len, d_k). mask: (seq_len, seq_len) bool, True = allowed.
    """
    d_k = Q.shape[-1]
    scores = Q @ K.swapaxes(-2, -1) / np.sqrt(d_k)   # (T, T) similarity scores
    if mask is not None:
        scores = np.where(mask, scores, -1e9)         # causal mask: block the future
    weights = softmax(scores, axis=-1)                # each row sums to 1
    output = weights @ V                              # weighted sum of values
    return output, weights


# ------------------------------------------------------------
# 3. POSITIONAL ENCODING
# ------------------------------------------------------------
def positional_encoding(seq_len: int, d_model: int) -> np.ndarray:
    """Sinusoidal positions: PE(pos, 2i) = sin(pos / 10000^(2i/d_model)), etc."""
    pos = np.arange(seq_len)[:, None]                       # (T, 1)
    i = np.arange(d_model)[None, :]                         # (1, d_model)
    angle_rates = 1.0 / np.power(10000.0, (2 * (i // 2)) / np.float32(d_model))
    angles = pos * angle_rates                              # (T, d_model)
    pe = np.zeros((seq_len, d_model))
    pe[:, 0::2] = np.sin(angles[:, 0::2])                   # even dims -> sin
    pe[:, 1::2] = np.cos(angles[:, 1::2])                   # odd dims -> cos
    return pe


# ------------------------------------------------------------
# 4. MULTI-HEAD ATTENTION
# ------------------------------------------------------------
def multi_head_attention(X, num_heads: int, d_model: int, causal: bool = True, seed: int = 0):
    """X: (T, d_model). Returns output (T, d_model) and attention weights (H, T, T)."""
    T = X.shape[0]
    assert X.shape[1] == d_model, "last dim of X must equal d_model"
    assert d_model % num_heads == 0, "d_model must be divisible by num_heads"
    d_head = d_model // num_heads

    rng = np.random.default_rng(seed)
    Wq = rng.normal(0, 1 / np.sqrt(d_model), (d_model, d_model))
    Wk = rng.normal(0, 1 / np.sqrt(d_model), (d_model, d_model))
    Wv = rng.normal(0, 1 / np.sqrt(d_model), (d_model, d_model))
    Wo = rng.normal(0, 1 / np.sqrt(d_model), (d_model, d_model))

    Q = X @ Wq
    K = X @ Wk
    V = X @ Wv

    def split_heads(M):
        # (T, d_model) -> (num_heads, T, d_head)
        return M.reshape(T, num_heads, d_head).transpose(1, 0, 2)

    Qh, Kh, Vh = split_heads(Q), split_heads(K), split_heads(V)
    mask = np.tril(np.ones((T, T), dtype=bool)) if causal else None

    head_outputs, all_weights = [], []
    for h in range(num_heads):
        out, w = scaled_dot_product_attention(Qh[h], Kh[h], Vh[h], mask)
        head_outputs.append(out)
        all_weights.append(w)

    concat = np.concatenate(head_outputs, axis=-1)   # (T, d_model)
    output = concat @ Wo                             # output projection
    return output, np.stack(all_weights)


# ------------------------------------------------------------
# DEMO
# ------------------------------------------------------------
def main():
    np.set_printoptions(precision=2, suppress=True, linewidth=120)

    sentence = "ai agents use tools to solve tasks"
    tokenizer = SimpleTokenizer().build(sentence + " transformers attend to every token")
    ids = tokenizer.encode(sentence)
    print("=" * 62)
    print("1. TOKENIZATION")
    print("=" * 62)
    print("sentence :", sentence)
    print("tokens   :", sentence.split())
    print("ids      :", ids)
    print("vocab    :", tokenizer.vocab)
    print("decoded  :", tokenizer.decode(ids))

    T = len(ids)
    d_model, num_heads = 8, 2

    # token embedding lookup: one random row per vocabulary word
    rng = np.random.default_rng(7)
    embedding_table = rng.normal(0, 0.5, (tokenizer.size, d_model))
    token_emb = embedding_table[ids]                 # (T, d_model)
    pos_emb = positional_encoding(T, d_model)        # (T, d_model)
    X = token_emb + pos_emb                          # input to attention

    print("\n" + "=" * 62)
    print("2. EMBEDDINGS + POSITIONAL ENCODING")
    print("=" * 62)
    print(f"token embeddings shape : {token_emb.shape}  (T={T}, d_model={d_model})")
    print(f"positional encoding shape: {pos_emb.shape}")
    print("first row of positional encoding:", pos_emb[0])
    print("second row of positional encoding:", pos_emb[1])

    print("\n" + "=" * 62)
    print("3. SCALED DOT-PRODUCT ATTENTION (single head, no mask)")
    print("=" * 62)
    Q, K, V = X, X, X
    out, w = scaled_dot_product_attention(Q, K, V, mask=None)
    print("Q shape:", Q.shape, " K shape:", K.shape, " V shape:", V.shape)
    print("scores = Q K^T / sqrt(d_k) has shape:", w.shape)
    print("attention weights (rows sum to 1):")
    print(w)
    print("row sums:", w.sum(axis=-1))
    print("output shape:", out.shape)

    print("\n" + "=" * 62)
    print("4. CAUSAL MASK (a token can only see itself and the past)")
    print("=" * 62)
    mask = np.tril(np.ones((T, T), dtype=bool))
    _, w_causal = scaled_dot_product_attention(Q, K, V, mask=mask)
    print("causal attention weights:")
    print(w_causal)
    print("row 0 (token 'ai'):", w_causal[0], "-> only sees itself (weight 1.0 on position 0)")
    print("row 0 sum:", w_causal[0].sum())

    print("\n" + "=" * 62)
    print("5. MULTI-HEAD ATTENTION")
    print("=" * 62)
    out_mha, weights = multi_head_attention(X, num_heads=num_heads, d_model=d_model, causal=True)
    print(f"heads={num_heads}, d_model={d_model}, d_head={d_model // num_heads}")
    print("output shape (T, d_model):", out_mha.shape)
    print("attention weights shape (H, T, T):", weights.shape)
    for h in range(num_heads):
        print(f"\nhead {h} attention (first 4 tokens):")
        print(weights[h][:4, :4])

    print("\nWhy multiple heads? Each head learns a different relationship "
          "(e.g. one head looks at the previous word, another at the verb).")
    print("\nDone. Next: run mini_gpt.py to build a tiny GPT.")


if __name__ == "__main__":
    main()
