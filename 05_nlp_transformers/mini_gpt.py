"""Project 05 (Part 2) - Mini GPT from Scratch (character-level, PyTorch)
=======================================================================
A tiny decoder-only Transformer that learns to predict the next character.

Covers:
  token embedding + position embedding
  causal self-attention (single head) -> multi-head attention
  feed-forward network, residual connections, LayerNorm
  Transformer block
  cross-entropy loss, AdamW, training loop
  autoregressive text generation (sample -> append -> repeat)

Run: python mini_gpt.py --steps 600
"""

import argparse

try:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
except ImportError:
    print("Missing PyTorch. Install with: pip install torch")
    raise SystemExit(1)

torch.manual_seed(1337)

# ------------------------------------------------------------
# 1. DATA + CHARACTER TOKENIZER
# ------------------------------------------------------------
text = (
    "once upon a time there was a small language model. "
    "it learned to predict the next character from the characters before it. "
    "at first its guesses were random and the loss was high. "
    "after many steps of training the loss went down and the text started to look real. "
    "attention lets every token look at the tokens that came before it. "
    "the model uses embeddings and positional information to understand order. "
    "this is a tiny gpt built from scratch for learning. "
) * 3

chars = sorted(set(text))
vocab_size = len(chars)
stoi = {ch: i for i, ch in enumerate(chars)}
itos = {i: ch for i, ch in enumerate(chars)}
encode = lambda s: [stoi[c] for c in s]
decode = lambda ids: "".join(itos[i] for i in ids)
data = torch.tensor(encode(text), dtype=torch.long)

n_train = int(0.9 * len(data))
train_data, val_data = data[:n_train], data[n_train:]

# ------------------------------------------------------------
# 2. HYPERPARAMETERS
# ------------------------------------------------------------
block_size = 32     # context length
batch_size = 32
n_embd = 64         # embedding dimension
n_head = 2          # attention heads
n_layer = 2         # transformer blocks


def get_batch(split):
    """Random batch of (input, target) where target is input shifted by one."""
    d = train_data if split == "train" else val_data
    ix = torch.randint(len(d) - block_size - 1, (batch_size,))
    x = torch.stack([d[i:i + block_size] for i in ix])
    y = torch.stack([d[i + 1:i + block_size + 1] for i in ix])
    return x, y


# ------------------------------------------------------------
# 3. TRANSFORMER BUILDING BLOCKS
# ------------------------------------------------------------
class Head(nn.Module):
    """One head of causal self-attention."""

    def __init__(self, head_size):
        super().__init__()
        self.key = nn.Linear(n_embd, head_size, bias=False)
        self.query = nn.Linear(n_embd, head_size, bias=False)
        self.value = nn.Linear(n_embd, head_size, bias=False)
        # lower-triangular mask = causal mask (cannot look into the future)
        self.register_buffer("tril", torch.tril(torch.ones(block_size, block_size)))

    def forward(self, x):
        B, T, C = x.shape
        k = self.key(x)      # (B, T, head_size)
        q = self.query(x)    # (B, T, head_size)
        # attention scores: (B, T, T)
        wei = q @ k.transpose(-2, -1) * (k.shape[-1] ** -0.5)
        wei = wei.masked_fill(self.tril[:T, :T] == 0, float("-inf"))
        wei = F.softmax(wei, dim=-1)
        v = self.value(x)
        return wei @ v       # (B, T, head_size)


class MultiHeadAttention(nn.Module):
    def __init__(self, num_heads, head_size):
        super().__init__()
        self.heads = nn.ModuleList([Head(head_size) for _ in range(num_heads)])
        self.proj = nn.Linear(n_embd, n_embd)

    def forward(self, x):
        out = torch.cat([h(x) for h in self.heads], dim=-1)
        return self.proj(out)


class FeedForward(nn.Module):
    """Simple MLP applied to each position independently."""

    def __init__(self, emb_dim):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(emb_dim, 4 * emb_dim),
            nn.ReLU(),
            nn.Linear(4 * emb_dim, emb_dim),
        )

    def forward(self, x):
        return self.net(x)


class Block(nn.Module):
    """Transformer block = attention + feed-forward, each with residual + LayerNorm."""

    def __init__(self, emb_dim, num_heads):
        super().__init__()
        head_size = emb_dim // num_heads
        self.sa = MultiHeadAttention(num_heads, head_size)
        self.ffwd = FeedForward(emb_dim)
        self.ln1 = nn.LayerNorm(emb_dim)
        self.ln2 = nn.LayerNorm(emb_dim)

    def forward(self, x):
        x = x + self.sa(self.ln1(x))       # residual connection
        x = x + self.ffwd(self.ln2(x))     # residual connection
        return x


class MiniGPT(nn.Module):
    def __init__(self):
        super().__init__()
        self.token_embedding = nn.Embedding(vocab_size, n_embd)
        self.position_embedding = nn.Embedding(block_size, n_embd)
        self.blocks = nn.Sequential(*[Block(n_embd, n_head) for _ in range(n_layer)])
        self.ln_f = nn.LayerNorm(n_embd)
        self.lm_head = nn.Linear(n_embd, vocab_size)   # logits over vocabulary

    def forward(self, idx, targets=None):
        B, T = idx.shape
        tok_emb = self.token_embedding(idx)                             # (B, T, n_embd)
        pos_emb = self.position_embedding(torch.arange(T, device=idx.device))
        x = tok_emb + pos_emb
        x = self.blocks(x)
        x = self.ln_f(x)
        logits = self.lm_head(x)                                        # (B, T, vocab_size)

        loss = None
        if targets is not None:
            B, T, C = logits.shape
            loss = F.cross_entropy(logits.view(B * T, C), targets.view(B * T))
        return logits, loss

    @torch.no_grad()
    def generate(self, idx, max_new_tokens):
        """Autoregressive generation: predict next char, append, repeat."""
        for _ in range(max_new_tokens):
            idx_cond = idx[:, -block_size:]      # crop to context window
            logits, _ = self(idx_cond)
            logits = logits[:, -1, :]            # only the last position
            probs = F.softmax(logits, dim=-1)
            idx_next = torch.multinomial(probs, num_samples=1)
            idx = torch.cat((idx, idx_next), dim=1)
        return idx


# ------------------------------------------------------------
# 4. TRAIN + GENERATE
# ------------------------------------------------------------
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--steps", type=int, default=600)
    parser.add_argument("--lr", type=float, default=3e-3)
    args = parser.parse_args()

    print(f"corpus chars={len(text)} | vocab={vocab_size} | train={len(train_data)} | val={len(val_data)}")
    print(f"config: block_size={block_size}, n_embd={n_embd}, n_head={n_head}, n_layer={n_layer}")

    model = MiniGPT()
    print("trainable parameters:", sum(p.numel() for p in model.parameters()))
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr)

    @torch.no_grad()
    def estimate_loss():
        out = {}
        model.eval()
        for split in ["train", "val"]:
            xb, yb = get_batch(split)
            _, loss = model(xb, yb)
            out[split] = loss.item()
        model.train()
        return out

    print("\nTraining:")
    for step in range(args.steps):
        xb, yb = get_batch("train")
        logits, loss = model(xb, yb)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        if step % 100 == 0 or step == args.steps - 1:
            losses = estimate_loss()
            print(f"step {step:4d} | train_loss={losses['train']:.4f} | val_loss={losses['val']:.4f}")

    print("\nGenerated text (300 characters):")
    context = torch.tensor([encode("the model ")], dtype=torch.long)
    generated = decode(model.generate(context, max_new_tokens=300)[0].tolist())
    print(generated)

    print("\nDone. Next: run hf_sentiment.py, then Project 06 - LLM & RAG.")


if __name__ == "__main__":
    main()
