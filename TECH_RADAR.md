# TECH RADAR - New AI Updates: Where to Read & How to Keep Up

> **எப்படி use பண்றது:** புது AI update கேள்விப்பட்டா, முதல்ல கீழே இருக்கிற **"1. Update type -> where to go first"** table-ஐ பாருங்க. எப்பவும் **official source முதல்ல, news/rumor கடைசி**.
> வாரம் ஒரு முறை **30 நிமிஷம் Radar Time** + மாதம் ஒரு முறை **Explore Day (2-3 hrs)**. Roadmap முடிக்கிற வரைக்கும் புது tech-ஐ chase பண்ணாதீங்க - note மட்டும் எழுதுங்க.

---

## 1. Update type -> where to go first

| Update type | 1st (official) | 2nd (technical) | 3rd (try / verify) |
|---|---|---|---|
| New model release (GPT / Claude / Gemini / Llama / Qwen / Mistral) | Company blog + model card | HF Papers / technical report + newsletter summary | HF model page, LMArena, Artificial Analysis, OpenRouter |
| New paper / algorithm | arXiv abstract | HF Papers (trending), alphaXiv / Connected Papers, Yannic Kilcher | GitHub code - reproduce a small version |
| New tool / framework / library | GitHub README + Releases | Official docs / blog | Quickstart in a sandbox file |
| New technique (RAG / agents / fine-tuning) | HF blog, LangChain / LlamaIndex blog | Newsletter deep dive + DeepLearning.AI short course | Implement one small feature in your own project |
| API feature / breaking change | API changelog | Migration guide in docs | Test one call in your own code |
| Industry news / funding / policy | The Batch, TLDR AI, Ben's Bites, Hacker News | MIT Technology Review | Verify with the official source |
| Benchmarks / leaderboards | LMArena, Artificial Analysis, SWE-bench, Open LLM Leaderboard | The benchmark paper | Compare on your own task |
| Free courses / tutorials | DeepLearning.AI short courses, HF Learn, Kaggle Learn, fast.ai | YouTube | Build a mini project |

---

## 2. Official AI Lab Blogs (primary source - no rumors)

| Source | Link | What you get |
|---|---|---|
| OpenAI News | https://openai.com/news/ | GPT/model launches, API updates, safety, research |
| Anthropic News | https://www.anthropic.com/news | Claude launches, policy, announcements |
| Anthropic Research | https://www.anthropic.com/research | Interpretability, alignment, safety papers |
| Anthropic Engineering | https://www.anthropic.com/engineering | How they build agents, context engineering, tool use |
| Google DeepMind Blog | https://deepmind.google/blog/ | Gemini, AlphaFold, research deep dives |
| Google AI Blog | https://blog.google/innovation-and-ai/technology/ai/ | Product + AI announcements from Google |
| Google Research Blog | https://research.google/blog/ | Research explained simply |
| Microsoft Research Blog | https://www.microsoft.com/en-us/research/blog/ | Research + open-source releases |
| Meta AI Engineering | https://engineering.fb.com/category/ai-research/ | Llama and Meta AI research/engineering |
| NVIDIA Generative AI Blog | https://blogs.nvidia.com/blog/category/generative-ai/ | Models, GPUs, inference, open models |
| Mistral AI News | https://mistral.ai/news/ | Mistral open/closed model releases |
| Cohere Blog | https://cohere.com/blog/ | Enterprise LLMs, embeddings, RAG |
| Stability AI News | https://stability.ai/news-updates | Image/video generative models |
| Qwen Blog | https://qwenlm.github.io/blog/ | Qwen models, technical reports |
| Apple Machine Learning Research | https://machinelearning.apple.com/ | On-device ML, multimodal research |
| Hugging Face Blog | https://huggingface.co/blog | New models, libraries, tutorials, benchmarks |
| AWS Machine Learning Blog | https://aws.amazon.com/blogs/machine-learning/ | Bedrock, SageMaker, deployment |
| Together AI Blog | https://www.together.ai/blog | Open-model inference, fine-tuning, GPU systems |
| Databricks Blog (Research) | https://www.databricks.com/blog/category/research | Data + AI, model training research |
| xAI News | https://x.ai/news | Grok releases (opens in browser; blocks automated checkers) |
| LMArena | https://lmarena.ai | Human-preference LLM leaderboard (opens in browser; blocks automated checkers) |

---

## 3. Model Hubs, Leaderboards & Benchmarks

| Site | Link | Use it for |
|---|---|---|
| Hugging Face - Trending Models | https://huggingface.co/models?sort=trending | What models people actually download this week |
| Hugging Face - Papers | https://huggingface.co/papers | Daily curated AI papers with code links |
| Hugging Face - Papers Trending | https://huggingface.co/papers/trending | Most discussed papers right now |
| Open LLM Leaderboard | https://huggingface.co/spaces/open-llm-leaderboard/open_llm_leaderboard | Open model benchmark scores |
| Ollama Library | https://ollama.com/library | Run open models locally in one command |
| OpenRouter Models | https://openrouter.ai/models | Compare models, prices, context lengths, providers |
| Artificial Analysis | https://artificialanalysis.ai/ | Independent speed / price / quality comparisons |
| LMArena | https://lmarena.ai | Chatbot Arena Elo (human votes) |
| SWE-bench | https://www.swebench.com/ | Coding-agent benchmark leaderboard |
| Epoch AI | https://epoch.ai/ | Trends, compute, scaling, benchmarks data |

---

## 4. Papers (read abstract + figures first, not the whole PDF)

| Source | Link | What it is |
|---|---|---|
| arXiv cs.CL | https://arxiv.org/list/cs.CL/recent | NLP, LLMs, RAG, agents papers |
| arXiv cs.CV | https://arxiv.org/list/cs.CV/recent | Vision, diffusion, multimodal papers |
| arXiv cs.LG | https://arxiv.org/list/cs.LG/recent | Machine learning methods |
| arXiv cs.AI | https://arxiv.org/list/cs.AI/recent | General AI |
| alphaXiv | https://www.alphaxiv.org/ | Discuss papers with the community |
| Semantic Scholar | https://www.semanticscholar.org/ | Search papers, citations, TLDR summaries |
| Connected Papers | https://www.connectedpapers.com/ | Visual map of related papers |
| Google Research Publications | https://research.google/pubs/ | Google's paper list |

---

## 5. Newsletters (pick ONE - don't subscribe to ten)

| Newsletter | Link | Style |
|---|---|---|
| The Batch (DeepLearning.AI) | https://www.deeplearning.ai/the-batch/ | Weekly, balanced, beginner-friendly |
| TLDR AI | https://tldr.tech/ai | Daily 5-minute headlines |
| Import AI (Jack Clark) | https://importai.substack.com/ | Weekly, policy + research analysis |
| Ben's Bites | https://www.bensbites.com/ | Daily product + tools news |
| Ahead of AI (Sebastian Raschka) | https://magazine.sebastianraschka.com/ | Deep technical LLM articles |
| Interconnects (Nathan Lambert) | https://www.interconnects.ai/ | Post-training, RLHF, open models |
| Latent Space | https://latent.space/ | AI engineering: agents, RAG, infra |
| Turing Post | https://www.turingpost.com/ | AI history, research, business |
| One Useful Thing (Ethan Mollick) | https://www.oneusefulthing.org/ | Practical use of AI |
| Simon Willison's Blog | https://simonwillison.net/ | Hands-on LLM tool reviews |
| Smol AI News | https://latent.space/news/ | Daily AI news digest for engineers |
| KDnuggets | https://www.kdnuggets.com/ | Tutorials + industry roundups |

---

## 6. Communities & Code Discovery

| Source | Link | Use it for |
|---|---|---|
| GitHub Trending | https://github.com/trending | What repos are hot today |
| GitHub Trending - Python | https://github.com/trending/python | Python AI projects |
| GitHub Topics - LLM | https://github.com/topics/llm | LLM repos by topic |
| GitHub Topics - Generative AI | https://github.com/topics/generative-ai | GenAI repos by topic |
| Hacker News | https://news.ycombinator.com/ | Tech discussion + paper/tool posts |
| Reddit r/LocalLLaMA | https://www.reddit.com/r/LocalLLaMA/ | Open models, local inference, quantizations |
| Reddit r/MachineLearning | https://www.reddit.com/r/MachineLearning/ | Papers, research discussion |
| Reddit r/artificial | https://www.reddit.com/r/artificial/ | General AI news |
| Kaggle Learn | https://www.kaggle.com/learn | Free hands-on micro-courses |

---

## 7. YouTube (watch when you need explanation, not every day)

| Channel | Link | Best for |
|---|---|---|
| Andrej Karpathy | https://www.youtube.com/@AndrejKarpathy | LLMs from scratch, deep intuition |
| 3Blue1Brown | https://www.youtube.com/@3blue1brown | Math + neural network visuals |
| StatQuest | https://www.youtube.com/@statquest | Statistics & ML explained simply |
| Yannic Kilcher | https://www.youtube.com/@YannicKilcher | Paper reviews |
| AI Explained | https://www.youtube.com/@aiexplained-official | New model / benchmark analysis |
| Two Minute Papers | https://www.youtube.com/@TwoMinutePapers | Research highlights |
| bycloud | https://www.youtube.com/@bycloudAI | AI news + model releases |
| DeepLearning.AI | https://www.youtube.com/@Deeplearningai | Short course lectures, events |

---

## 8. Docs & Changelogs (when a model/tool you use gets updated)

| Tool | Link |
|---|---|
| OpenAI API Changelog | https://developers.openai.com/api/docs/changelog |
| Google Gemini API Changelog | https://ai.google.dev/gemini-api/docs/changelog |
| Anthropic (Claude) Docs | https://docs.anthropic.com/ |
| PyTorch Blog | https://pytorch.org/blog/ |
| TensorFlow Blog | https://blog.tensorflow.org/ |
| LangChain Blog | https://www.langchain.com/blog |
| LlamaIndex Blog | https://www.llamaindex.ai/blog |
| Ollama Blog | https://ollama.com/blog |
| vLLM Blog | https://vllm.ai/blog/ |

---

## 9. Free Courses (to actually learn the new thing)

| Course | Link |
|---|---|
| DeepLearning.AI Short Courses | https://www.deeplearning.ai/short-courses/ |
| Hugging Face Learn (all courses) | https://huggingface.co/learn |
| Hugging Face LLM Course | https://huggingface.co/learn/llm-course |
| fast.ai | https://www.fast.ai/ |
| Kaggle Learn | https://www.kaggle.com/learn |
| Microsoft Generative AI for Beginners | https://github.com/microsoft/generative-ai-for-beginners |

---

## 10. Weekly Radar Routine (30 minutes, once a week)

| Time | What to do |
|---|---|
| 0-10 min | Read ONE newsletter (The Batch or TLDR AI) - headlines + one deep item |
| 10-20 min | Skim Hugging Face Papers Trending + GitHub Trending (top 5 each) |
| 20-25 min | Open ONE official lab blog (OpenAI / Anthropic / DeepMind / HF) |
| 25-30 min | Write 3 bullets in **[WATCHLIST.md](WATCHLIST.md)** using the template below |

**Monthly Explore Day (2-3 hours):** pick ONE item from the watchlist -> try it in a sandbox (one file, 30-50 lines) -> score Keep / Drop -> write 3 lines on what you learned.

---

## 11. Watchlist Template (the ready file is **[WATCHLIST.md](WATCHLIST.md)** - just add rows there)

| Date | Update (one line) | Related concept I already know | Needed now? (Yes / Later / Ignore) | Tried? | Decision (Keep / Drop) |
|---|---|---|---|---|---|
| 2026-12-27 | Example: new open model with 1M context | Transformers, RAG chunking | Later | No | - |

---

## 12. Filter - 5 questions before you learn any new thing

1. Does it solve a problem I have **right now**?
2. Is it from an **official source** / real docs / real code?
3. Is it a **new concept** or just a **new tool**? (new tool = 1-2 days; new concept = add to STUDY_GUIDE)
4. Is there real adoption (docs, releases, community, benchmarks) or only hype?
5. Can I try it in **under 1 hour**?

If 3 or more answers are "no" -> put it on the watchlist and move on.

---

## 13. How to read ONE new update in 30 minutes

1. **(5 min) Official announcement** - what launched, why it matters, availability.
2. **(10 min) Model card / README / abstract** - what is new, limitations, license, price, context size.
3. **(10 min) One technical source** - paper blog, design doc, changelog, or newsletter deep dive.
4. **(5 min) Try it** - one API call / quickstart / compare it on your own task (if it is a tool or model).
5. **(5 min) Note it** - 3 lines in `WATCHLIST.md` (what, related concept, needed now?).

---

## 14. Rules to stay fast (and not go crazy)

1. **Official first, news last.** Announcements from the lab, then technical details, then commentary.
2. **One newsletter, one YouTube channel, one community.** More sources = more noise, not more knowledge.
3. **Don't switch your roadmap mid-way.** Explore only on the monthly Explore Day.
4. **6-month test for hype.** If people still use it after 6 months, learn it properly.
5. **New tech = old concept + new wrapper.** Map it to what you learned in Projects 01-10 (tokenization, attention, embeddings, retrieval, ReAct, Docker, RLHF...).
6. **Learn when needed, not when announced.** You can pick up most new tools in 1-3 days once the fundamentals are strong.

> All links in this file were HTTP-checked. Two sites (LMArena, xAI) block automated checkers but open normally in a browser.
