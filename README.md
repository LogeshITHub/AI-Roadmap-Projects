# AI Roadmap Projects (Scratch -> Advanced)

Each folder = one phase of the roadmap = **one complete project** that covers **all the key concepts** of that phase.
Do them in order. Every project has its own `README.md` with the concept checklist, how to run, and extension tasks.

## Setup (once)

> NOTE: Python is not installed on this machine yet. Install it first.

1. Go to <https://www.python.org/downloads/> and install **Python 3.11 or 3.12**.
2. During install, tick **"Add python.exe to PATH"**.
3. Open a new terminal and check:
   ```powershell
   python --version
   pip --version
   ```
4. For each project, create an isolated environment (recommended):
   ```powershell
   cd AI-Roadmap-Projects\01_python_math_foundation
   python -m venv .venv
   .venv\Scripts\Activate.ps1
   pip install -r requirements.txt
   python main.py
   ```
   (If PowerShell blocks activation: `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned` once.)

## Project Index & Progress Tracker

| # | Folder | Phase | Project | Key Concepts Covered | Done |
|---|--------|-------|---------|----------------------|------|
| 01 | `01_python_math_foundation` | Foundation | Smart Calculator & Math Lab | Python basics, OOP, file I/O, errors, linear algebra, calculus, probability, statistics | [ ] |
| 02 | `02_data_science` | Data Science | IPL Match Analysis Pipeline | NumPy, Pandas, cleaning, feature engineering, SQL, groupby, matplotlib, insights | [ ] |
| 03 | `03_machine_learning` | Machine Learning | End-to-End ML Pipeline | Regression, classification, clustering, preprocessing, metrics, CV, GridSearch, overfitting | [ ] |
| 04 | `04_deep_learning` | Deep Learning | NN from scratch + PyTorch CNN + RNN | Neural nets, forward/backprop, activation, loss, optimizers, CNN, RNN/LSTM | [ ] |
| 05 | `05_nlp_transformers` | NLP & Transformers | Attention Lab + Mini GPT + HF Sentiment | Tokenization, embeddings, positional encoding, self-attention, multi-head, causal mask, GPT, HF | [ ] |
| 06 | `06_llm_rag` | LLM Engineering | RAG Chatbot over your notes | Chunking, embeddings, vector store, cosine similarity, retrieval, prompting, LLM API, eval | [ ] |
| 07 | `07_generative_ai` | Generative AI | Diffusion from Scratch + Image Gen | Forward noising, schedules, time embeddings, noise prediction, reverse sampling, diffusion pipeline | [ ] |
| 08 | `08_agentic_ai` | Agentic AI | ReAct Agent + Multi-Agent Team | Tools/function calling, ReAct loop, memory/scratchpad, sandboxing, multi-agent, MCP concept | [ ] |
| 09 | `09_mlops_deployment` | MLOps | Model API with FastAPI + Docker | Train/save model, REST API, Pydantic validation, tests, logging, metrics, Docker, deployment | [ ] |
| 10 | `10_advanced_ai` | Advanced | RL GridWorld + RLHF Reward Model | RL, Q-learning, exploration, rewards, reward model, Bradley-Terry, RLHF, best-of-N, papers | [ ] |

## Study Guides - every concept, algorithm & technique per topic

Each project folder has a **`STUDY_GUIDE.md`**: concept map, concept/algorithm tables, formulas cheat sheet,
common mistakes, self-test questions, and a mastery checklist. Study order per topic:
**[FLOWCHART.png](#flowcharts--one-png-per-topic)** (big picture + order) -> `README.md` (project) -> **`STUDY_GUIDE.md`** (theory) -> **[REFERENCES.md](01_python_math_foundation/REFERENCES.md)** (concept-by-concept links) + code -> self-test.

| Project | Study Guide | Main things inside |
|---------|-------------|--------------------|
| 01 | [STUDY_GUIDE.md](01_python_math_foundation/STUDY_GUIDE.md) | Python concepts, linear algebra, calculus, probability, statistics, distributions |
| 02 | [STUDY_GUIDE.md](02_data_science/STUDY_GUIDE.md) | NumPy, Pandas, cleaning, SQL, feature engineering, visualization |
| 03 | [STUDY_GUIDE.md](03_machine_learning/STUDY_GUIDE.md) | 15+ ML algorithms, metrics, CV/tuning, clustering, PCA, pitfalls |
| 04 | [STUDY_GUIDE.md](04_deep_learning/STUDY_GUIDE.md) | Activations, losses, backprop, optimizers, CNN, RNN/LSTM, regularization |
| 05 | [STUDY_GUIDE.md](05_nlp_transformers/STUDY_GUIDE.md) | Tokenization, TF-IDF, Word2Vec, attention, transformer families, decoding |
| 06 | [STUDY_GUIDE.md](06_llm_rag/STUDY_GUIDE.md) | Prompting, embeddings, ANN/vector DB, RAG pipeline, advanced RAG, evals, security |
| 07 | [STUDY_GUIDE.md](07_generative_ai/STUDY_GUIDE.md) | GAN, VAE, autoregressive, DDPM/DDIM, CFG, latent diffusion, CLIP, FID |
| 08 | [STUDY_GUIDE.md](08_agentic_ai/STUDY_GUIDE.md) | ReAct, planning, tools, MCP, memory, multi-agent, safety, agent evals |
| 09 | [STUDY_GUIDE.md](09_mlops_deployment/STUDY_GUIDE.md) | MLOps lifecycle, tracking, API design, Docker, testing, deployment strategies, drift monitoring |
| 10 | [STUDY_GUIDE.md](10_advanced_ai/STUDY_GUIDE.md) | RL/MDP/Bellman, Q-learning, DQN, policy gradients, PPO, RLHF, DPO, alignment, scaling laws |

## Flowcharts - one PNG per topic

Each project folder has a **`FLOWCHART.png`** that shows the whole topic in one picture. Every flowchart has:
1. **WHY / HOW / OUTPUT / WHERE** at the top - why the topic exists, how it works in one line, what the project produces, and where it sits on the roadmap.
2. **Priority map** - stages in read order (1st, next, later) with tier colours: `START HERE` -> `CORE` -> `APPLY` -> `ADVANCED`.
3. **Vertical flow** - one card per stage: **all concepts / algorithms / techniques** inside it (★ = must-master), plus **WHY IT EXISTS**, **HOW IT WORKS**, **WHERE IT IS USED**, and **TRAP TO AVOID**. The arrow between stages says **FEEDS INTO** (what this stage gives the next one).
4. **Roadmap connection** - PREVIOUS -> THIS PROJECT -> NEXT, with a sentence explaining what connects them.

| Project | Flowchart | Stages | Topic (in one line) |
|---------|-----------|--------|---------------------|
| 01 | [FLOWCHART.png](01_python_math_foundation/FLOWCHART.png) | 7 | Python basics -> engineering -> linear algebra -> calculus -> probability -> statistics -> main.py |
| 02 | [FLOWCHART.png](02_data_science/FLOWCHART.png) | 9 | Data concepts -> cleaning -> NumPy -> Pandas -> SQL -> feature engineering -> visualisation -> EDA/stats -> bigger tools |
| 03 | [FLOWCHART.png](03_machine_learning/FLOWCHART.png) | 9 | Framing -> preprocessing -> regression -> classification -> imbalance/CV -> unsupervised -> interpretability -> tuning -> end-to-end |
| 04 | [FLOWCHART.png](04_deep_learning/FLOWCHART.png) | 8 | Building blocks -> backprop/optimizers -> regularization -> PyTorch -> CNNs -> RNNs -> autoencoders/generative -> debugging |
| 05 | [FLOWCHART.png](05_nlp_transformers/FLOWCHART.png) | 7 | Tokenization -> classical reps/embeddings -> attention -> Transformer -> LLM concepts/decoding -> Hugging Face/tasks -> project |
| 06 | [FLOWCHART.png](06_llm_rag/FLOWCHART.png) | 8 | LLM API -> prompting -> embeddings/vector search -> RAG pipeline -> RAG vs fine-tune -> evals -> production/security -> tools |
| 07 | [FLOWCHART.png](07_generative_ai/FLOWCHART.png) | 7 | Model families -> GAN -> VAE -> diffusion forward/reverse -> architecture/conditioning -> multimodal -> evaluation |
| 08 | [FLOWCHART.png](08_agentic_ai/FLOWCHART.png) | 10 | Fundamentals -> patterns -> tools -> MCP -> memory -> multi-agent -> frameworks -> safety -> evaluation -> code mapping |
| 09 | [FLOWCHART.png](09_mlops_deployment/FLOWCHART.png) | 10 | Lifecycle -> reproducibility -> tracking -> serving/API -> Docker/deploy -> testing -> monitoring -> retraining -> security/cost/LLMOps -> project |
| 10 | [FLOWCHART.png](10_advanced_ai/FLOWCHART.png) | 9 | RL framework/MDP -> Bellman/tabular -> exploration -> deep RL -> policy gradients/PPO -> reward modelling -> DPO & alternatives -> beyond roadmap -> project |

> How to read a flowchart: open the PNG -> read the **Priority Map** first -> then go card by card top to bottom. Inside a card, the blue **WHY** and **HOW** boxes explain the idea; the red **TRAP** box lists the mistake to avoid. Finish a stage only when every ★ item is clear.

## References for every concept, algorithm & technique (REFERENCES.md)

Each project folder has a **`REFERENCES.md`** that maps **every concept / algorithm / technique in that topic's `STUDY_GUIDE.md`**
to a real, verified reference (GitHub repo, official docs, paper, notebook, course or blog). Every file has:
1. **Concept-by-concept tables** (same numbering as `STUDY_GUIDE.md`) - e.g. for ML: each algorithm row -> its sklearn docs page + notebook + paper; for Diffusion: each step (forward schedule, DDPM loss, CFG, DDIM, ControlNet...) -> its paper/notebook.
2. **Whole-project GitHub repos** tiered **Beginner -> Intermediate -> Advanced**.
3. **Other sources** - Kaggle datasets/notebooks, Hugging Face courses/docs, YouTube, papers, books, benchmarks.
4. **What to look for in reference code** + search tips to find more yourself.

> All links were HTTP-checked (363 unique links across the 10 files; only 2 sites - realpython.com and lmarena.ai - sometimes block automated checkers but open fine in a browser).

| Project | REFERENCES.md (concept-by-concept) | STUDY_GUIDE.md | Best beginner GitHub match | Best advanced GitHub match |
|---------|-----------------------------------|----------------|----------------------------|----------------------------|
| 01 Foundation | [REFERENCES.md](01_python_math_foundation/REFERENCES.md) | [STUDY_GUIDE.md](01_python_math_foundation/STUDY_GUIDE.md) | Asabeneh/30-Days-Of-Python | fastai/numerical-linear-algebra, mml-book |
| 02 Data Science | [REFERENCES.md](02_data_science/REFERENCES.md) | [STUDY_GUIDE.md](02_data_science/STUDY_GUIDE.md) | KeithGalli/Pandas-Data-Science-Tasks | pandas-dev/pandas + IPL notebooks |
| 03 Machine Learning | [REFERENCES.md](03_machine_learning/REFERENCES.md) | [STUDY_GUIDE.md](03_machine_learning/STUDY_GUIDE.md) | microsoft/ML-For-Beginners | ageron/handson-ml3, rasbt/machine-learning-book, shap |
| 04 Deep Learning | [REFERENCES.md](04_deep_learning/REFERENCES.md) | [STUDY_GUIDE.md](04_deep_learning/STUDY_GUIDE.md) | mrdbourke/pytorch-deep-learning | karpathy/nn-zero-to-hero, aladdinpersson/Machine-Learning-Collection |
| 05 NLP & Transformers | [REFERENCES.md](05_nlp_transformers/REFERENCES.md) | [STUDY_GUIDE.md](05_nlp_transformers/STUDY_GUIDE.md) | rasbt/LLMs-from-scratch | karpathy/nanoGPT, hyunwoongko/transformer, huggingface/peft |
| 06 LLM & RAG | [REFERENCES.md](06_llm_rag/REFERENCES.md) | [STUDY_GUIDE.md](06_llm_rag/STUDY_GUIDE.md) | NirDiamant/RAG_Techniques | langchain, llama_index, faiss, graphrag, ragas, mlabonne/llm-course |
| 07 Generative AI | [REFERENCES.md](07_generative_ai/REFERENCES.md) | [STUDY_GUIDE.md](07_generative_ai/STUDY_GUIDE.md) | huggingface/diffusion-models-class | CompVis/latent-diffusion, openai/guided-diffusion, ControlNet, CLIP |
| 08 Agentic AI | [REFERENCES.md](08_agentic_ai/REFERENCES.md) | [STUDY_GUIDE.md](08_agentic_ai/STUDY_GUIDE.md) | huggingface/agents-course, babyagi | langgraph, autogen, MCP SDK, MetaGPT, smolagents, SWE-bench |
| 09 MLOps | [REFERENCES.md](09_mlops_deployment/REFERENCES.md) | [STUDY_GUIDE.md](09_mlops_deployment/STUDY_GUIDE.md) | DataTalksClub/mlops-zoomcamp | GokuMohandas/Made-With-ML, mlflow, BentoML, evidently, dvc |
| 10 Advanced RL/RLHF | [REFERENCES.md](10_advanced_ai/REFERENCES.md) | [STUDY_GUIDE.md](10_advanced_ai/STUDY_GUIDE.md) | dennybritz/reinforcement-learning | cleanrl, huggingface/trl, OpenRLHF, DPO, openvla |

### How to use the concept-by-concept references
1. Pick a concept row in `REFERENCES.md` -> open the linked docs/notebook/paper -> read/run it.
2. Come back and implement the same concept in our project's code (or in a notebook).
3. Answer the matching **Self-test** question in `STUDY_GUIDE.md` without looking.
4. Tick that concept in the **Mastery checklist** only when you can explain it + code it.

### How to study from a whole reference project (important)
1. **Run it first** -> see what it does.
2. **Read the README + file structure** -> map each file to concepts you learned in our project.
3. **Compare**: where is their approach different from ours? (write 3 differences)
4. **Copy nothing blindly** - rebuild 1 feature in your own project in your own style.
5. **Break it**: change a hyperparameter, remove a step, see what fails.
6. Note the best repos + what you learned in your GitHub README.

## New AI updates - where to read & how to keep up

AI changes every week, but your roadmap should not. Use **[TECH_RADAR.md](TECH_RADAR.md)** as your "radar":
- **Update type -> where to go first** table (new model, new paper, new tool, API change, news, benchmark, course).
- Verified links to **official AI lab blogs** (OpenAI, Anthropic, Google DeepMind, Meta, NVIDIA, Mistral, Qwen, Hugging Face...).
- **Leaderboards & benchmarks** (HF trending, LMArena, Artificial Analysis, Open LLM Leaderboard, SWE-bench, OpenRouter).
- **Papers** (arXiv, HF Papers, alphaXiv, Semantic Scholar), **newsletters** (The Batch, TLDR AI, Import AI, Ahead of AI, Latent Space...), **communities**, **YouTube**, **docs/changelogs**, **free courses**.
- **Weekly 30-minute radar routine**, 5-question filter, and how to read one new update in 30 minutes.
- **[WATCHLIST.md](WATCHLIST.md)** - ready-made file to log each new update you notice (date, update, source, related concept, needed now? -> Later/Yes/Ignore, tried?, Keep/Drop) + monthly Explore Day log + quarterly review.

**Rule:** 80% of your time on fundamentals (this roadmap), 20% on awareness (radar). New tech is usually an old concept with a new wrapper - finish the roadmap first, try new tools only on the monthly Explore Day.

## Project -> social media content - `daily-ai-update` skill

After studying a topic and building a **practice project** in its own folder, open OpenCode and say: `write post for my project <folder>` (or `daily-ai-update`, `LinkedIn content for this project`).

The skill will:
1. **Analyze your project folder** - files, code, README, libraries, functions, data, output images (`scripts/analyze_project.mjs`).
2. **Write content only** into `<project>/social/`:
   - `content-brief.md` - what the project is, verified facts vs assumptions, content angles, things not to claim
   - `linkedin.md` - 3 hook options + main post (150-220 words) + short version + **Tanglish version** + hashtags + image idea + first comment
   - `x-thread.md` - 5-8 post thread + single tweet
   - `instagram.md` - caption (English + Tanglish) + 5-7 slide carousel outline
3. Run a **secret/path check** on `social/` (`CLEAN` required) and show a short preview + posting tips.

It **does not** post to social media, does **not** run git push, and does **not** change your project code/README. You review, replace placeholders (`<your-repo-link>`), push to GitHub and post manually. Skill files: `.opencode/skills/daily-ai-update/`.

## Golden Rules

1. Read the project `README.md` first -> understand the concept checklist.
2. Run the code, read the code line by line, break it, fix it.
3. Complete the **"Your Turn"** tasks in each README before moving on.
4. Push every project to GitHub.
5. Write 5 lines of notes in your own words after each project.

Happy learning!
