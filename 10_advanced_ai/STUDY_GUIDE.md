# Project 10 - STUDY GUIDE: All Concepts, Algorithms & Techniques
### Reinforcement Learning + RLHF / DPO + Beyond (Alignment, Scaling, Modern LLM techniques)

> Companions: `README.md`, `REFERENCES.md`, `q_learning_gridworld.py`, `rlhf_reward_model.py`, `papers_and_resources.md`.

---

## 1. CONCEPT MAP
```
Reinforcement Learning
 ├── Framework: agent, env, state, action, reward, policy, value, return, discount
 ├── MDP + Bellman equations
 ├── Tabular: Dynamic Programming, Monte Carlo, TD(0), SARSA, Q-learning
 ├── Function approx: DQN (replay, target net), Double/Dueling/Distributional (brief)
 ├── Policy-based: REINFORCE, Actor-Critic, A2C, GAE, TRPO -> PPO
 ├── Continuous: DDPG, TD3, SAC (brief)
 └── Bandits: ε-greedy, UCB, Thompson sampling

RLHF / Alignment
 ├── Preference data + Bradley-Terry reward model
 ├── Pipeline: SFT -> Reward Model -> RL (PPO with KL penalty)
 ├── Alternatives: DPO, IPO, KTO, ORPO, GRPO, best-of-N, RLAIF
 └── Issues: reward hacking, alignment tax, evaluation (arena Elo)

Beyond the roadmap (know the names)
 ├── Reasoning/test-time compute, scaling laws, Mixture of Experts, quantization, distillation
 ├── Multimodal, embodied AI/robotics (VLA), world models
 └── Safety: interpretability, red-teaming, scalable oversight
```

---

## 2. RL FRAMEWORK
| Term | Meaning / formula |
|---|---|
| Agent / Environment | learner & decision maker / everything outside it |
| State `s` | information about the environment (must be Markov) |
| Action `a` | choice available to the agent |
| Policy `π(a\|s)` | mapping from states to action probabilities (deterministic or stochastic) |
| Reward `r` | scalar feedback per step |
| Return `G_t` | discounted sum of future rewards: `Σ γᵏ r_{t+k+1}` |
| Discount `γ` | 0..1, how much future rewards matter |
| Value `V(s)` | expected return starting from state s following π |
| Action-value `Q(s,a)` | expected return starting from s, taking a, then following π |
| Advantage `A(s,a)` | `Q(s,a) − V(s)` — how much better an action is than average |
| Episode | start -> terminal state |
| Model-based vs model-free | learns environment model vs learns values/policy directly |
| On-policy vs off-policy | learn from current policy data vs any data (replay) |
| Exploration vs exploitation | try new actions vs use known best |
| MDP | `(S, A, P, R, γ)` Markov Decision Process |
| Terminal state | episode ends (goal/trap); future value = 0 |

---

## 3. BELLMAN EQUATIONS
- **Bellman expectation (policy evaluation):** `V^π(s) = Σ_a π(a|s) Σ_{s',r} p(s',r|s,a) [r + γ V^π(s')]`
- **Bellman optimality:** `V*(s) = max_a Σ_{s',r} p(s',r|s,a)[r + γ V*(s')]`
- **Q optimality:** `Q*(s,a) = Σ_{s',r} p(s',r|s,a)[r + γ max_{a'} Q*(s',a')]`
- **Q-learning update (TD control, off-policy):** `Q(s,a) ← Q(s,a) + α [r + γ max_{a'} Q(s',a') − Q(s,a)]`
- **SARSA update (on-policy):** `Q(s,a) ← Q(s,a) + α [r + γ Q(s',a') − Q(s,a)]` (a' = actual next action)
- **TD error:** `δ = r + γ max Q(s') − Q(s,a)`

---

## 4. ALGORITHM FAMILIES

### 4.1 Tabular RL
| Algorithm | Idea | Notes |
|---|---|---|
| Dynamic Programming (policy iteration / value iteration) | need full model, sweep all states | exact but needs MDP model |
| Monte Carlo control | average complete-episode returns | needs episode end; high variance |
| TD(0) / TD(λ) | update from one step (bootstrapping) | lower variance, biased |
| **SARSA** | on-policy TD control | uses actual next action |
| **Q-learning** | off-policy TD control (our GridWorld) | learns greedy policy while exploring |
| n-step / eligibility traces | between MC and TD | bridge |

### 4.2 Exploration
| Strategy | Detail |
|---|---|
| ε-greedy | with prob ε random, else argmax Q |
| ε decay | explore early → exploit later (our project) |
| optimistic initialization | high initial Q encourages trying |
| UCB | pick action maximizing `Q(a) + c√(ln t / N(a))` |
| Thompson sampling | sample from posterior per action (Beta) |
| Softmax / Boltzmann | sample proportional to `exp(Q/τ)` |

### 4.3 Deep RL
| Algorithm | Key idea |
|---|---|
| **DQN** | Q-network + **experience replay** + **target network**; discrete actions |
| Double DQN | decouple action selection & evaluation to reduce overestimation |
| Dueling DQN | separate V(s) and A(s,a) streams |
| Prioritized replay | sample high-TD-error transitions more |
| REINFORCE | Monte Carlo policy gradient: `∇J = E[∇log π(a|s)·G_t]` |
| Actor-Critic | actor (policy) + critic (value); lower variance |
| A2C / A3C | advantage actor-critic (sync/async) |
| GAE | generalized advantage estimation (bias-variance knob λ) |
| TRPO | trust region policy update (constraint) |
| **PPO** | clipped surrogate objective (simple & stable, default in RLHF) |
| DDPG / TD3 / SAC | actor-critic for continuous actions (off-policy) |
| Offline RL / Behavior Cloning | learn from fixed logged data / imitate expert actions |

---

## 5. POLICY GRADIENTS & PPO
- **Policy gradient theorem:** `∇_θ J(θ) = E[∇_θ log π_θ(a|s) · A(s,a)]`
- **Advantage:** `A(s,a) = Q(s,a) − V(s)`; GAE: `A_t = Σ (γλ)^l δ_{t+l}`
- **PPO clipped objective:** `L^CLIP = E[ min( r_t(θ)Â_t, clip(r_t(θ), 1−ε, 1+ε)Â_t ) ]`, where `r_t(θ) = π_θ(a|s)/π_old(a|s)`
- **KL penalty (RLHF):** `reward_total = r_θ(x,y) − β·KL(π_RL(y|x) ‖ π_SFT(y|x))` — prevents drifting too far

---

## 6. RLHF (Reinforcement Learning from Human Feedback)
```
1. SFT: fine-tune base LLM on demonstrations
2. Collect comparisons: humans pick preferred answer between two outputs (y_w, y_l)
3. Train reward model r_φ with Bradley-Terry loss
4. RL: optimize policy π to maximize r_φ − β·KL(π ‖ π_SFT)   (PPO / GRPO / best-of-N)
```
| Concept | Formula / detail |
|---|---|
| **Bradley-Terry model** | `P(y_w > y_l) = σ(r(x, y_w) − r(x, y_l))` |
| **Reward model loss** | `L = −E[log σ(r(x, y_w) − r(x, y_l))]` |
| Our toy implementation | linear reward `r(x)=w·x`, logistic loss, 10% label noise |
| Pairwise accuracy | fraction of pairs where reward model agrees with true preference |
| Best-of-N | sample N answers, pick argmax reward model (our policy step) |
| Reward hacking | model exploits reward model flaws (too long, sycophantic, unsafe) |
| KL penalty / β | keep policy near SFT model to avoid reward hacking & collapse |
| RLAIF / Constitutional AI | AI feedback instead of human labels |
| Evaluation | win-rate vs baseline, Chatbot Arena Elo, safety evals, reward model accuracy |

### RLHF alternatives
| Method | Idea |
|---|---|
| **DPO** | closed-form loss directly on preference pairs; no reward model, no RL loop |
| DPO loss | `−log σ( β[log π_θ(y_w|x)/π_ref(y_w|x) − log π_θ(y_l|x)/π_ref(y_l|x)] )` |
| IPO | identity preference optimization (fixes DPO overfitting) |
| KTO | uses binary good/bad labels (no pairs needed) |
| ORPO | combines SFT + preference in one stage |
| GRPO | group-relative policy optimization (no critic; used by DeepSeek) |
| Best-of-N / rejection sampling | simplest inference-time alignment |

---

## 7. BEYOND THE ROADMAP (concept awareness)
| Topic | One-line idea |
|---|---|
| Scaling laws | loss falls as a power law with params/compute/data (Kaplan); Chinchilla: scale data & params together (~20 tokens/param) |
| Test-time compute / reasoning models | spend more tokens "thinking" at inference (o-series, R1-style) |
| RL for reasoning (RLVR) | RL with verifiable rewards (math/code answers) |
| Mixture of Experts (MoE) | route each token to few expert sub-networks -> big capacity, cheaper compute |
| Quantization | int8/int4 weights (GPTQ, AWQ, GGUF) -> smaller/faster |
| Distillation | student model trained on teacher outputs |
| Speculative decoding | small draft model + big model verify -> faster generation |
| Long context | RoPE scaling, ring attention, KV-cache compression |
| Multimodal / VLM | image/audio/video tokens fed to LLM |
| Embodied AI / robotics | VLA models (RT-2, OpenVLA), world models (Genie, Sora-like) |
| Interpretability | probing, sparse autoencoders, circuits, activation steering |
| Alignment & safety | red-teaming, jailbreak defenses, scalable oversight, evals |
| Continual / online learning | update models without full retraining (catastrophic forgetting challenge) |
| Federated learning | train across devices without sharing raw data |

---

## 8. COMMON MISTAKES
1. Updating Q for terminal states with future value (should be 0 when done).
2. Forgetting to decay ε -> never converges to greedy policy.
3. γ too low -> short-sighted agent (our project: adjust γ and observe).
4. α too high -> Q-values oscillate.
5. Using on-policy update (SARSA) where off-policy (Q-learning) is needed, and vice versa.
6. Reward scale issues in RLHF (reward model over-optimized -> reward hacking).
7. Missing KL penalty / β -> policy drifts to gibberish that fools the reward model.
8. Evaluating reward model on training pairs (leakage) -> use held-out pairs.
9. Thinking DPO trains a reward model (it doesn't; it uses the implicit policy/reference ratio).
10. Comparing RL algorithms by one seed/run (high variance; need multiple seeds).

---

## 9. SELF-TEST
1. Define state, action, reward, policy, value, Q, advantage in your own words.
2. Write the Q-learning update and explain why it is off-policy.
3. Q-learning vs SARSA: difference on a cliff-walking example.
4. Why does DQN need experience replay and a target network?
5. Derive the policy gradient (REINFORCE) update intuitively.
6. Write the PPO clipped objective and explain the clip.
7. Explain the RLHF pipeline (SFT → RM → RL) and the role of the KL penalty.
8. Write the Bradley-Terry loss and DPO loss.
9. What is reward hacking? Give 3 LLM examples and mitigations.
10. What do scaling laws and Chinchilla say about training budget?
11. What is best-of-N and why is it a simple form of alignment?

## 10. MASTERY CHECKLIST
- [ ] I can code Q-learning for a new GridWorld and tune α, γ, ε
- [ ] I can explain every term in the Bellman equation
- [ ] I can explain DQN, actor-critic, PPO at a conceptual + math level
- [ ] I can train a linear reward model with Bradley-Terry loss and evaluate it
- [ ] I can explain RLHF vs DPO vs best-of-N
- [ ] I can explain reward hacking, KL penalty, and evaluation of aligned models
- [ ] I know the names/concepts of modern LLM techniques (MoE, scaling laws, RLVR, quantization, etc.)
- [ ] I read at least 3 papers from `papers_and_resources.md` and wrote summaries
- [ ] I completed all "Your Turn" tasks in Project 10
