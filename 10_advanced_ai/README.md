# Project 10 - RL GridWorld + RLHF Reward Model (Advanced)

> Visual overview: **[FLOWCHART.png](FLOWCHART.png)** (whole topic in one image) | Full study material: **[STUDY_GUIDE.md](STUDY_GUIDE.md)** (all concepts, algorithms, techniques) | Concept-by-concept references & reference projects: **[REFERENCES.md](REFERENCES.md)**

**Goal:** Understand how AI *learns from rewards* - first with classic Reinforcement Learning (Q-learning),
then with the RLHF pipeline that trains modern chat models (reward model on human preferences + best-of-N policy optimization).

## Concepts covered
### Part 1 - `q_learning_gridworld.py` (standard library only)
- **Reinforcement Learning framework**: agent, environment, state, action, reward, policy
- GridWorld environment: start `S`, goal `G` (+1 reward), trap `T` (-1 reward), walls `#`, step cost
- **Q-table**: `Q[state][action]` = expected total future reward
- **Bellman update / Q-learning**: `Q[s,a] += alpha * (r + gamma * max Q[s'] - Q[s,a])`
- **Exploration vs exploitation**: epsilon-greedy policy with epsilon decay
- Hyperparameters: learning rate `alpha`, discount factor `gamma`, episodes
- Terminal states, max steps per episode
- Extracting the learned policy (arrows) and following the greedy path from start to goal
- Measuring learning: average reward first episodes vs last episodes

### Part 2 - `rlhf_reward_model.py` (NumPy)
- **RLHF pipeline**: SFT -> Reward Model -> RL / DPO
- **Preference data**: pairs (preferred response, rejected response) from "human" labels
- **Bradley-Terry model**: `P(y_w > y_l) = sigmoid(r(x_w) - r(x_l))`
- **Reward model training**: linear reward `r(x) = w·x`, binary cross-entropy preference loss, gradient descent
- Label noise (10% flipped preferences) to make it realistic
- **Pairwise accuracy** evaluation of the reward model
- **Policy optimization (simplified)**: sample N candidate responses, pick the one with highest reward (best-of-N)
- Comparing true quality: random pick vs reward-model-selected pick
- What PPO / DPO add on top (explained in README)

### Part 3 - `papers_and_resources.md`
- Must-read papers with one-line summaries (Transformer, GPT-3, Scaling Laws, InstructGPT/RLHF, DPO, ReAct, RAG, DDPM...)
- Advanced topics & specialization tracks

## Files
- `q_learning_gridworld.py`
- `rlhf_reward_model.py`
- `papers_and_resources.md`
- `requirements.txt`

## How to run
```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt

python q_learning_gridworld.py
python rlhf_reward_model.py
```

## How RLHF works (short version)
1. **SFT**: fine-tune a base LLM on demonstrations.
2. **Reward model**: humans compare pairs of answers; train a model to predict which answer is preferred
   (this project's Part 2).
3. **RL optimization**: update the LLM to maximize reward, with a KL penalty so it does not drift too far from the SFT model.
   - **PPO** does this with policy gradients.
   - **DPO** skips the separate reward model and optimizes directly on preference pairs with a closed-form loss.
4. **Best-of-N** (this project) is the simplest possible "policy optimization": generate N answers, let the reward model pick the best.

## Your Turn
1. In GridWorld, change `gamma` to 0.5 and 0.99. How does the learned path change?
2. Add a second trap or move the walls; re-train and print the new policy.
3. Add a `--episodes` argument and experiment with 100 vs 3000 episodes.
4. In the RLHF demo, change label noise from 10% to 30% and watch pairwise accuracy drop.
5. Implement a **DPO-style loss** for a toy 2-action policy and compare with the reward-model approach.
6. Read one paper from `papers_and_resources.md` and write a 10-line summary in your own words.

## Interview questions
- What is the difference between Q-learning (off-policy) and SARSA (on-policy)?
- Why is exploration needed in RL?
- What is the role of the KL penalty in RLHF?
- Why do we train a reward model instead of asking humans to label every generated answer?
- What is reward hacking and how can it happen in RLHF?
