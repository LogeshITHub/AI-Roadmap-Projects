# Project 10 - REFERENCES: Concept-by-Concept (RL, RLHF, DPO & Beyond)

> **எப்படி use பண்றது:** `STUDY_GUIDE.md`-ல இருக்கிற ஒவ்வொரு concept / algorithm / technique-க்கும் கீழே verified reference link கொடுத்திருக்கேன்.
> Concept படிங்க -> linked repo/paper/docs பாருங்க -> `q_learning_gridworld.py`, `rlhf_reward_model.py`-ல code பண்ணுங்க -> Study Guide checklist tick.

---

## 1. CONCEPT-BY-CONCEPT REFERENCES

### 1.1 RL Framework (Study Guide section 2)

| Term / Concept | Code / GitHub | Docs / course / paper |
|---|---|---|
| Agent, environment, state, action, policy, reward, return, discount `γ` | [ShangtongZhang/reinforcement-learning-an-introduction](https://github.com/ShangtongZhang/reinforcement-learning-an-introduction), [dennybritz/reinforcement-learning](https://github.com/dennybritz/reinforcement-learning) | [Spinning Up - RL Intro](https://spinningup.openai.com/en/latest/spinningup/rl_intro.html), [HF Deep RL Course](https://huggingface.co/learn/deep-rl-course/unit0/introduction), [Stanford CS234](https://web.stanford.edu/class/cs234/) |
| `V(s)`, `Q(s,a)`, advantage `A = Q - V`, episode, terminal state | [ShangtongZhang/reinforcement-learning-an-introduction](https://github.com/ShangtongZhang/reinforcement-learning-an-introduction) | [Spinning Up - RL Intro](https://spinningup.openai.com/en/latest/spinningup/rl_intro.html), [Lilian Weng - RL Overview](https://lilianweng.github.io/posts/2018-02-19-rl-overview/) |
| Model-based vs model-free, on-policy vs off-policy, exploration vs exploitation | [dennybritz/reinforcement-learning](https://github.com/dennybritz/reinforcement-learning), [vwxyzjn/cleanrl](https://github.com/vwxyzjn/cleanrl) | [Lilian Weng - RL Overview](https://lilianweng.github.io/posts/2018-02-19-rl-overview/), [Spinning Up](https://spinningup.openai.com), [Stanford CS234](https://web.stanford.edu/class/cs234/) |
| MDP `(S, A, P, R, γ)`, Gymnasium environment API (`reset`, `step`, reward, done) | [Farama-Foundation/Gymnasium](https://github.com/Farama-Foundation/Gymnasium), `q_learning_gridworld.py` (this folder) | [Gymnasium docs](https://gymnasium.farama.org), [Gymnasium - Environment creation tutorial](https://gymnasium.farama.org/tutorials/gymnasium_basics/environment_creation/) |

### 1.2 Bellman Equations & Tabular RL (Study Guide sections 3, 4.1)

| Concept / Algorithm | Code / GitHub | Docs / book code |
|---|---|---|
| Bellman expectation, Bellman optimality, Q optimality | [ShangtongZhang/reinforcement-learning-an-introduction](https://github.com/ShangtongZhang/reinforcement-learning-an-introduction) | [Spinning Up - RL Intro](https://spinningup.openai.com/en/latest/spinningup/rl_intro.html), [Lilian Weng - RL Overview](https://lilianweng.github.io/posts/2018-02-19-rl-overview/), [Stanford CS234](https://web.stanford.edu/class/cs234/) |
| **Q-learning** update (off-policy) and TD error | `q_learning_gridworld.py` (this folder), [dennybritz/reinforcement-learning](https://github.com/dennybritz/reinforcement-learning), [ShangtongZhang/reinforcement-learning-an-introduction](https://github.com/ShangtongZhang/reinforcement-learning-an-introduction) | [Spinning Up - RL Intro](https://spinningup.openai.com/en/latest/spinningup/rl_intro.html), [HF Deep RL Course](https://huggingface.co/learn/deep-rl-course/unit0/introduction) |
| **SARSA** update (on-policy), Q-learning vs SARSA (cliff walking) | [dennybritz/reinforcement-learning](https://github.com/dennybritz/reinforcement-learning), [ShangtongZhang/reinforcement-learning-an-introduction](https://github.com/ShangtongZhang/reinforcement-learning-an-introduction) | [Lilian Weng - RL Overview](https://lilianweng.github.io/posts/2018-02-19-rl-overview/), [Stanford CS234](https://web.stanford.edu/class/cs234/) |
| Dynamic programming (policy iteration / value iteration) | [ShangtongZhang/reinforcement-learning-an-introduction](https://github.com/ShangtongZhang/reinforcement-learning-an-introduction) | [Stanford CS234](https://web.stanford.edu/class/cs234/), [Lilian Weng - RL Overview](https://lilianweng.github.io/posts/2018-02-19-rl-overview/) |
| Monte Carlo control, TD(0) / TD(λ), n-step, eligibility traces | [dennybritz/reinforcement-learning](https://github.com/dennybritz/reinforcement-learning), [ShangtongZhang/reinforcement-learning-an-introduction](https://github.com/ShangtongZhang/reinforcement-learning-an-introduction) | [Lilian Weng - RL Overview](https://lilianweng.github.io/posts/2018-02-19-rl-overview/), [Spinning Up](https://spinningup.openai.com) |

### 1.3 Exploration Techniques (Study Guide section 4.2)

| Strategy | Code / GitHub | Docs / course |
|---|---|---|
| ε-greedy, ε decay, optimistic initialization | `q_learning_gridworld.py`, [ShangtongZhang/reinforcement-learning-an-introduction](https://github.com/ShangtongZhang/reinforcement-learning-an-introduction) | [HF Deep RL Course](https://huggingface.co/learn/deep-rl-course/unit0/introduction), [Gymnasium docs](https://gymnasium.farama.org) |
| UCB, Thompson sampling (Beta posterior), softmax/Boltzmann | [dennybritz/reinforcement-learning](https://github.com/dennybritz/reinforcement-learning), [ShangtongZhang/reinforcement-learning-an-introduction](https://github.com/ShangtongZhang/reinforcement-learning-an-introduction) | [Stanford CS234](https://web.stanford.edu/class/cs234/), [Lilian Weng - RL Overview](https://lilianweng.github.io/posts/2018-02-19-rl-overview/) |

### 1.4 Deep RL & Policy Gradients (Study Guide sections 4.3, 5)

| Algorithm / Concept | Code / GitHub | Paper / docs |
|---|---|---|
| **DQN**, experience replay, target network | [vwxyzjn/cleanrl](https://github.com/vwxyzjn/cleanrl), [huggingface/deep-rl-class](https://github.com/huggingface/deep-rl-class) | [DQN paper (Mnih et al., 2013)](https://arxiv.org/abs/1312.5602), [HF Deep RL Course](https://huggingface.co/learn/deep-rl-course/unit0/introduction) |
| Double DQN, Dueling DQN, prioritized replay | [vwxyzjn/cleanrl](https://github.com/vwxyzjn/cleanrl) | [Lilian Weng - RL Overview](https://lilianweng.github.io/posts/2018-02-19-rl-overview/), [HF Deep RL Course](https://huggingface.co/learn/deep-rl-course/unit0/introduction) |
| **REINFORCE** (Monte Carlo policy gradient) | [openai/spinningup](https://github.com/openai/spinningup) | [Spinning Up - Policy Gradient](https://lilianweng.github.io/posts/2018-04-08-policy-gradient/), [Spinning Up](https://spinningup.openai.com) |
| Actor-Critic, A2C/A3C, GAE | [vwxyzjn/cleanrl](https://github.com/vwxyzjn/cleanrl) | [Spinning Up - RL Intro](https://spinningup.openai.com/en/latest/spinningup/rl_intro.html), [Lilian Weng - Policy Gradient](https://lilianweng.github.io/posts/2018-04-08-policy-gradient/) |
| TRPO -> **PPO** (clipped surrogate objective `L^CLIP`) | [vwxyzjn/cleanrl](https://github.com/vwxyzjn/cleanrl) (`ppo.py`), [openai/spinningup](https://github.com/openai/spinningup) | [Spinning Up - PPO](https://spinningup.openai.com/en/latest/algorithms/ppo.html), [PPO paper (Schulman et al., 2017)](https://arxiv.org/abs/1707.06347), [Lilian Weng - Policy Gradient](https://lilianweng.github.io/posts/2018-04-08-policy-gradient/) |
| DDPG, TD3, SAC (continuous actions) | [openai/spinningup](https://github.com/openai/spinningup) | [Spinning Up - DDPG](https://spinningup.openai.com/en/latest/algorithms/ddpg.html), [Spinning Up - SAC](https://spinningup.openai.com/en/latest/algorithms/sac.html) |
| Offline RL / behavior cloning | [vwxyzjn/cleanrl](https://github.com/vwxyzjn/cleanrl) | [Lilian Weng - RL Overview](https://lilianweng.github.io/posts/2018-02-19-rl-overview/), [Stanford CS234](https://web.stanford.edu/class/cs234/) |

### 1.5 RLHF - Reward Modeling & Policy Optimization (Study Guide section 6)

| Concept / Step | Code / GitHub | Paper / docs / blog |
|---|---|---|
| Pipeline: SFT -> preference comparisons -> reward model -> RL with KL penalty | [huggingface/trl](https://github.com/huggingface/trl), [OpenRLHF/OpenRLHF](https://github.com/OpenRLHF/OpenRLHF) | [InstructGPT / RLHF paper (Ouyang et al., 2022)](https://arxiv.org/abs/2203.02155), [HF Blog - Illustrating RLHF](https://huggingface.co/blog/rlhf), [TRL docs](https://huggingface.co/docs/trl/index) |
| **Bradley-Terry model** `P(y_w > y_l) = σ(r(y_w) - r(y_l))` and reward-model loss | `rlhf_reward_model.py` (this folder), [huggingface/trl](https://github.com/huggingface/trl) | [InstructGPT paper](https://arxiv.org/abs/2203.02155), [HF Blog - RLHF](https://huggingface.co/blog/rlhf), [TRL RewardTrainer docs](https://huggingface.co/docs/trl/reward_trainer) |
| PPO with KL penalty (`reward - β·KL(π‖π_SFT)`) in RLHF | [huggingface/trl](https://github.com/huggingface/trl), [OpenRLHF/OpenRLHF](https://github.com/OpenRLHF/OpenRLHF) | [TRL PPOTrainer docs](https://huggingface.co/docs/trl/ppo_trainer), [HF Blog - RLHF](https://huggingface.co/blog/rlhf), [InstructGPT paper](https://arxiv.org/abs/2203.02155) |
| Pairwise accuracy, best-of-N / rejection sampling | `rlhf_reward_model.py` (`best_of_n`) | [HF Blog - RLHF](https://huggingface.co/blog/rlhf), [InstructGPT paper](https://arxiv.org/abs/2203.02155) |
| Reward hacking, KL penalty / `β`, alignment tax | [OpenRLHF/OpenRLHF](https://github.com/OpenRLHF/OpenRLHF) | [HF Blog - RLHF](https://huggingface.co/blog/rlhf), [InstructGPT paper](https://arxiv.org/abs/2203.02155) |
| RLAIF / Constitutional AI, evaluation (win-rate, arena Elo, safety evals, RM accuracy) | [huggingface/trl](https://github.com/huggingface/trl) | [LMArena](https://lmarena.ai), [HF Blog - RLHF](https://huggingface.co/blog/rlhf), [TRL docs](https://huggingface.co/docs/trl/index) |

### 1.6 RLHF Alternatives - DPO, IPO, KTO, ORPO, GRPO (Study Guide section 6)

| Method | Code / GitHub | Paper / docs |
|---|---|---|
| **DPO** (closed-form preference loss, no reward model, no RL loop) | [eric-mitchell/direct-preference-optimization](https://github.com/eric-mitchell/direct-preference-optimization), [huggingface/trl](https://github.com/huggingface/trl) | [DPO paper (Rafailov et al., 2023)](https://arxiv.org/abs/2305.18290), [TRL DPOTrainer docs](https://huggingface.co/docs/trl/dpo_trainer), [HF Blog - DPO/TRL](https://huggingface.co/blog/dpo-trl) |
| IPO (identity preference optimization) | [huggingface/trl](https://github.com/huggingface/trl) | [TRL DPOTrainer docs](https://huggingface.co/docs/trl/dpo_trainer), [DPO paper](https://arxiv.org/abs/2305.18290) |
| KTO (binary good/bad labels), ORPO (SFT + preference in one stage) | [huggingface/trl](https://github.com/huggingface/trl) | [KTO paper](https://arxiv.org/abs/2402.01306), [ORPO paper](https://arxiv.org/abs/2403.07691), [TRL docs](https://huggingface.co/docs/trl/index) |
| GRPO (group-relative, no critic), PPO/DPO/GRPO at scale with reward-model serving | [OpenRLHF/OpenRLHF](https://github.com/OpenRLHF/OpenRLHF) | [GRPO paper (DeepSeekMath, 2024)](https://arxiv.org/abs/2402.03300), [TRL docs](https://huggingface.co/docs/trl/index) |
| Best-of-N / rejection sampling as inference-time alignment | `rlhf_reward_model.py` (this folder) | [HF Blog - RLHF](https://huggingface.co/blog/rlhf), [InstructGPT paper](https://arxiv.org/abs/2203.02155) |

### 1.7 Beyond the Roadmap - Modern LLM Techniques (Study Guide section 7)

| Topic | Reference |
|---|---|
| Scaling laws, Chinchilla (data & params scale together) | [Scaling Laws paper (Kaplan et al., 2020)](https://arxiv.org/abs/2001.08361), [Chinchilla paper (Hoffmann et al., 2022)](https://arxiv.org/abs/2203.15556) |
| Test-time compute / reasoning models, RLVR (RL with verifiable rewards) | [GRPO paper](https://arxiv.org/abs/2402.03300), [OpenRLHF](https://github.com/OpenRLHF/OpenRLHF), project `papers_and_resources.md` |
| MoE, quantization, distillation, speculative decoding, long context | [mlabonne/llm-course](https://github.com/mlabonne/llm-course), [HF LLM Course](https://huggingface.co/learn/llm-course), `papers_and_resources.md` |
| Multimodal / VLM | [haotian-liu/LLaVA](https://github.com/haotian-liu/LLaVA), [NielsRogge/Transformers-Tutorials](https://github.com/NielsRogge/Transformers-Tutorials) |
| Embodied AI / robotics (VLA models) | [openvla/openvla](https://github.com/openvla/openvla) |
| Interpretability, alignment & safety, evals | [HF Blog - RLHF](https://huggingface.co/blog/rlhf), [LMArena](https://lmarena.ai), [OWASP Top 10 for LLMs](https://owasp.org/www-project-top-10-for-large-language-model-applications/), `papers_and_resources.md` |
| Continual / online learning, federated learning | [mlabonne/llm-course](https://github.com/mlabonne/llm-course), [HF LLM Course](https://huggingface.co/learn/llm-course), `papers_and_resources.md` |

### 1.8 Common Mistakes & Self-test (Study Guide sections 8-9)

| Topic | Reference |
|---|---|
| Common mistakes (terminal state update, no ε decay, γ too low, α too high, SARSA vs Q-learning mix-up, reward over-optimization, missing KL penalty, RM evaluated on train pairs, DPO misconception, single-seed comparisons) | [Spinning Up - RL Intro](https://spinningup.openai.com/en/latest/spinningup/rl_intro.html), [HF Deep RL Course](https://huggingface.co/learn/deep-rl-course/unit0/introduction), [HF Blog - RLHF](https://huggingface.co/blog/rlhf), [TRL docs](https://huggingface.co/docs/trl/index) |
| Self-test (Q-learning update, SARSA vs Q-learning, DQN replay/target net, REINFORCE, PPO clip, RLHF pipeline + KL, Bradley-Terry/DPO loss, reward hacking, scaling laws, best-of-N) | [Spinning Up](https://spinningup.openai.com), [PPO paper](https://arxiv.org/abs/1707.06347), [DPO paper](https://arxiv.org/abs/2305.18290), [InstructGPT paper](https://arxiv.org/abs/2203.02155), [TRL docs](https://huggingface.co/docs/trl/index) |

---

## 2. WHOLE-PROJECT GITHUB REPOS (Beginner -> Intermediate -> Advanced)

| Level | Repo | என்ன படிக்கணும் |
|---|---|---|
| Beginner | [dennybritz/reinforcement-learning](https://github.com/dennybritz/reinforcement-learning) | Classic RL notebooks: Q-learning, SARSA, TD, DQN, policy gradients step by step |
| Beginner | [ShangtongZhang/reinforcement-learning-an-introduction](https://github.com/ShangtongZhang/reinforcement-learning-an-introduction) | Sutton & Barto book code: every example (gridworld included) |
| Beginner | [huggingface/deep-rl-class](https://github.com/huggingface/deep-rl-class) | HF Deep RL course: Q-learning, DQN, PPO hands-on units |
| Beginner | [Farama-Foundation/Gymnasium](https://github.com/Farama-Foundation/Gymnasium) | Standard RL environments: `Env` API (`reset`/`step`/reward/done) - build your own GridWorld |
| Intermediate | [vwxyzjn/cleanrl](https://github.com/vwxyzjn/cleanrl) | Single-file RL implementations: read `ppo.py` for clean deep RL |
| Intermediate | [openai/spinningup](https://github.com/openai/spinningup) | Educational deep RL: policy gradients, actor-critic, PPO explained with code |
| Intermediate | [huggingface/trl](https://github.com/huggingface/trl) | RLHF / DPO / reward modeling library: `PPOTrainer`, `DPOTrainer`, `RewardTrainer` + examples |
| Advanced | [OpenRLHF/OpenRLHF](https://github.com/OpenRLHF/OpenRLHF) | Distributed RLHF framework: PPO/DPO/GRPO at scale, reward-model serving, Ray-based |
| Advanced | [eric-mitchell/direct-preference-optimization](https://github.com/eric-mitchell/direct-preference-optimization) | Official DPO implementation: DPO loss, preference data format, comparison with PPO |
| Advanced | [openvla/openvla](https://github.com/openvla/openvla) | Open vision-language-action model for robotics (beyond roadmap) |

---

## 3. OTHER SOURCES

- **OpenAI Spinning Up (free):** https://spinningup.openai.com | [RL Intro](https://spinningup.openai.com/en/latest/spinningup/rl_intro.html) | [PPO](https://spinningup.openai.com/en/latest/algorithms/ppo.html) | [DDPG](https://spinningup.openai.com/en/latest/algorithms/ddpg.html) | [SAC](https://spinningup.openai.com/en/latest/algorithms/sac.html)
- **Gymnasium docs:** https://gymnasium.farama.org | [Environment creation tutorial](https://gymnasium.farama.org/tutorials/gymnasium_basics/environment_creation/)
- **HF TRL docs:** [Index](https://huggingface.co/docs/trl/index) | [RewardTrainer](https://huggingface.co/docs/trl/reward_trainer) | [PPOTrainer](https://huggingface.co/docs/trl/ppo_trainer) | [DPOTrainer](https://huggingface.co/docs/trl/dpo_trainer)
- **HF Deep RL Course:** https://huggingface.co/learn/deep-rl-course/unit0/introduction
- **Stanford CS234 - Reinforcement Learning:** https://web.stanford.edu/class/cs234/
- **Lilian Weng blogs:** [RL Overview](https://lilianweng.github.io/posts/2018-02-19-rl-overview/) | [Policy Gradient Algorithms](https://lilianweng.github.io/posts/2018-04-08-policy-gradient/)
- **HF blog posts:** [Illustrating RLHF](https://huggingface.co/blog/rlhf) | [DPO with TRL](https://huggingface.co/blog/dpo-trl)
- **LMArena (human preference leaderboard):** https://lmarena.ai
- **Book:** *Reinforcement Learning: An Introduction* (Sutton & Barto) - code: [ShangtongZhang/reinforcement-learning-an-introduction](https://github.com/ShangtongZhang/reinforcement-learning-an-introduction)
- **Papers:** [InstructGPT / RLHF](https://arxiv.org/abs/2203.02155) | [DPO](https://arxiv.org/abs/2305.18290) | [PPO](https://arxiv.org/abs/1707.06347) | [DQN](https://arxiv.org/abs/1312.5602) | [GRPO](https://arxiv.org/abs/2402.03300) | [KTO](https://arxiv.org/abs/2402.01306) | [ORPO](https://arxiv.org/abs/2403.07691) | [Scaling Laws](https://arxiv.org/abs/2001.08361) | [Chinchilla](https://arxiv.org/abs/2203.15556)
- **DeepLearning.AI short courses:** https://www.deeplearning.ai/short-courses/ (search "RLHF", "reinforcement learning from human feedback")
- **Other courses:** [mlabonne/llm-course](https://github.com/mlabonne/llm-course) | [HF LLM Course](https://huggingface.co/learn/llm-course)

---

## 4. WHAT TO LOOK FOR IN REFERENCE CODE
1. Environment `step()` returning `(next_state, reward, terminated, truncated, info)`.
2. Q-learning update vs SARSA update; epsilon decay schedules.
3. Replay buffer + target network (DQN) and why both are needed.
4. TRL: `RewardTrainer` data format (chosen/rejected pairs) and `DPOTrainer` beta (KL strength).
5. PPO: clipped objective, value loss, KL penalty in RLHF.
6. Multiple seeds / evaluation runs (RL is high variance).

## 5. FIND MORE YOURSELF
- GitHub search: `q learning gridworld python`, `rlhf from scratch`, `dpo implementation pytorch`, `ppo cleanrl explained`, `grpo implementation`
- Kaggle: search "reinforcement learning" notebooks
