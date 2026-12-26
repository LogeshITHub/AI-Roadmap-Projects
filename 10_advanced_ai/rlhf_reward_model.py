"""Project 10 (Part 2) - RLHF mini demo: reward model + best-of-N policy
=====================================================================
RLHF pipeline (simplified):
  1. Collect preference pairs (preferred answer > rejected answer)
  2. Train a reward model with the Bradley-Terry loss:
         P(preferred > rejected) = sigmoid(r(preferred) - r(rejected))
         loss = -log sigmoid(r(preferred) - r(rejected))
  3. Optimize the policy to maximize the reward model's score
     (here: "best-of-N" - sample N candidate answers, keep the highest reward)

Toy setup:
  A response has 3 features: [helpfulness, honesty, conciseness]
  True quality = 0.6*helpfulness + 0.3*honesty + 0.1*conciseness  (unknown to the reward model)

Run: python rlhf_reward_model.py
"""

import numpy as np

rng = np.random.default_rng(42)


def true_quality(x):
    """The hidden 'real' quality of responses (used only by simulated humans)."""
    return 0.6 * x[:, 0] + 0.3 * x[:, 1] + 0.1 * x[:, 2]


def sigmoid(z):
    return 1.0 / (1.0 + np.exp(-np.clip(z, -500, 500)))


# ------------------------------------------------------------
# 1. PREFERENCE DATA
# ------------------------------------------------------------
N = 4000
responses = rng.random((N, 3))          # pool of candidate answers
scores = true_quality(responses)

n_pairs = 3000
i = rng.integers(0, N, n_pairs)
j = rng.integers(0, N, n_pairs)
different = i != j
i, j = i[different], j[different]
diff = scores[i] - scores[j]

preferred = np.where(diff > 0, i, j)    # human prefers the higher true quality
rejected = np.where(diff > 0, j, i)

# 10% noisy labels (humans sometimes disagree / make mistakes)
noise = rng.random(len(preferred)) < 0.10
new_preferred = np.where(noise, rejected, preferred)
new_rejected = np.where(noise, preferred, rejected)
preferred, rejected = new_preferred, new_rejected

X_pref = responses[preferred]
X_rej = responses[rejected]
print("=" * 64)
print("RLHF MINI DEMO - REWARD MODEL FROM HUMAN PREFERENCES")
print("=" * 64)
print(f"response pool: {N} | preference pairs: {len(preferred)} | label noise: 10%")
print("features = [helpfulness, honesty, conciseness]")
print("true quality weights (hidden from model) = [0.6, 0.3, 0.1]")

# ------------------------------------------------------------
# 2. TRAIN REWARD MODEL (linear: r(x) = w . x) with Bradley-Terry loss
# ------------------------------------------------------------
w = np.zeros(3)
lr = 0.5
epochs = 400

print("\nTraining reward model (Bradley-Terry preference loss, gradient descent):")
for epoch in range(epochs):
    d = X_pref @ w - X_rej @ w                       # reward difference
    # loss = -mean(log sigmoid(d))
    # gradient = -mean((1 - sigmoid(d)) * (x_pref - x_rej))
    grad = -((1.0 - sigmoid(d))[:, None] * (X_pref - X_rej)).mean(axis=0)
    w -= lr * grad

    if epoch % 100 == 0 or epoch == epochs - 1:
        loss = -np.mean(np.log(sigmoid(d) + 1e-12))
        acc = np.mean((d > 0) == np.ones_like(d, dtype=bool))
        print(f"  epoch {epoch:3d} | loss={loss:.4f} | pairwise acc={acc:.3f}")

print("\nLearned reward weights :", np.round(w, 3))
print("True quality weights   : [0.6 0.3 0.1]")
print("(reward model recovered the direction of human quality from preferences alone)")

# evaluate pairwise accuracy on fresh pairs
i2 = rng.integers(0, N, 1000)
j2 = rng.integers(0, N, 1000)
m = i2 != j2
i2, j2 = i2[m], j2[m]
d2 = responses[i2] @ w - responses[j2] @ w
true_diff = scores[i2] - scores[j2]
pair_acc = np.mean((d2 > 0) == (true_diff > 0))
print(f"pairwise accuracy vs true quality on 1000 new pairs: {pair_acc * 100:.1f}%")

# ------------------------------------------------------------
# 3. POLICY OPTIMIZATION (simplified RLHF): best-of-N
# ------------------------------------------------------------
print("\nPolicy optimization: best-of-N (generate N answers, reward model picks best):")
n_prompts, n_candidates = 2000, 5
candidates = rng.random((n_prompts, n_candidates, 3))   # N answers per prompt
rewards = candidates @ w                                 # reward model scores
best_idx = rewards.argmax(axis=1)
selected = candidates[np.arange(n_prompts), best_idx]    # best-of-N choice
random_pick = candidates[:, 0]                           # baseline: just take the first answer

q_random = true_quality(random_pick).mean()
q_best = true_quality(selected).mean()
print(f"  average TRUE quality | random answer : {q_random:.3f}")
print(f"  average TRUE quality | best-of-5     : {q_best:.3f}")
print(f"  improvement          : +{q_best - q_random:.3f} ({(q_best / q_random - 1) * 100:.1f}%)")
print("\nReal RLHF goes further: PPO updates the LLM's own token probabilities with this reward,")
print("with a KL penalty to stay close to the SFT model. DPO optimizes preferences directly")
print("without a separate reward model.")

# top features for a good response according to the reward model
print("\nWhat the reward model values most: helpfulness > honesty > conciseness (approx.)")
print("\nDone. All 10 projects complete!")


if __name__ == "__main__":
    pass
