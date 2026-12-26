"""Project 04 (Part 3) - Character-level LSTM text generator
=========================================================
Covers: sequences, Embedding, LSTM, hidden state, next-character prediction,
cross-entropy over a vocabulary, sampling from a trained model.

Run: python pytorch_rnn_text.py
"""

try:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
except ImportError:
    print("Missing PyTorch. Install with: pip install torch")
    raise SystemExit(1)

torch.manual_seed(42)

TEXT = (
    "artificial intelligence is changing the world. "
    "ai agents can use tools and solve tasks. "
    "machine learning learns patterns from data. "
    "deep learning uses neural networks with many layers. "
    "language models predict the next token again and again. "
) * 4

chars = sorted(set(TEXT))
vocab_size = len(chars)
stoi = {ch: i for i, ch in enumerate(chars)}
itos = {i: ch for i, ch in enumerate(chars)}
encode = lambda s: [stoi[c] for c in s]
decode = lambda ids: "".join(itos[i] for i in ids)
data = torch.tensor(encode(TEXT), dtype=torch.long)

print(f"corpus length: {len(TEXT)} chars | vocab size: {vocab_size}")
print("first 50 chars:", repr(TEXT[:50]))


class CharRNN(nn.Module):
    def __init__(self, vocab_size, embed_dim=32, hidden_dim=64):
        super().__init__()
        self.embed = nn.Embedding(vocab_size, embed_dim)
        self.lstm = nn.LSTM(embed_dim, hidden_dim, batch_first=True)
        self.fc = nn.Linear(hidden_dim, vocab_size)

    def forward(self, x, hidden=None):
        e = self.embed(x)                          # (B, T) -> (B, T, embed_dim)
        out, hidden = self.lstm(e, hidden)         # out: (B, T, hidden_dim)
        logits = self.fc(out)                      # (B, T, vocab_size)
        return logits, hidden


SEQ_LEN = 20
BATCH = 16
model = CharRNN(vocab_size)
optimizer = torch.optim.Adam(model.parameters(), lr=5e-3)

print("\nTraining (next-character prediction):")
for step in range(1, 301):
    # random starting positions -> input chunk and target = chunk shifted by 1
    starts = torch.randint(0, len(data) - SEQ_LEN - 1, (BATCH,))
    x = torch.stack([data[s:s + SEQ_LEN] for s in starts])
    y = torch.stack([data[s + 1:s + SEQ_LEN + 1] for s in starts])

    logits, _ = model(x)
    loss = F.cross_entropy(logits.reshape(-1, vocab_size), y.reshape(-1))
    optimizer.zero_grad()
    loss.backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)  # RNN gradient clipping
    optimizer.step()

    if step % 50 == 0 or step == 1:
        print(f"step {step:3d} | loss={loss.item():.4f}")

# ---- generate text by sampling one char at a time ----
print("\nGenerated text (temperature=0.8):")
model.eval()
with torch.no_grad():
    x = torch.tensor(encode("artificial intelligence "))
    hidden = None
    generated = []
    for _ in range(160):
        logits, hidden = model(x, hidden)
        next_logits = logits[:, -1, :] / 0.8
        probs = F.softmax(next_logits, dim=-1)
        next_id = torch.multinomial(probs, num_samples=1)
        generated.append(next_id.item())
        x = next_id
    print("artificial intelligence " + decode(generated))

print("\nDone. Next: Project 05 - NLP & Transformers.")
