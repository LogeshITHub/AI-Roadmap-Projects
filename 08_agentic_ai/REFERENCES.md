# Project 08 - REFERENCES: Concept-by-Concept (Agentic AI / Tools / MCP / Multi-Agent)

> **எப்படி use பண்றது:** `STUDY_GUIDE.md`-ல இருக்கிற ஒவ்வொரு concept / algorithm / technique-க்கும் கீழே verified reference link கொடுத்திருக்கேன்.
> Concept படிங்க -> linked repo/course/paper-ல example பாருங்க -> `tools.py`, `agent.py`, `multi_agent.py`-ல code பண்ணுங்க -> Study Guide checklist tick.

---

## 1. CONCEPT-BY-CONCEPT REFERENCES

### 1.1 Agent Fundamentals (Study Guide section 2)

| Concept | Code / GitHub | Docs / course |
|---|---|---|
| Agent = LLM + tools + loop + memory; autonomy levels (chatbot -> copilot -> agent -> autonomous) | [huggingface/agents-course](https://github.com/huggingface/agents-course), [microsoft/ai-agents-for-beginners](https://github.com/microsoft/ai-agents-for-beginners) | [HF Agents Course](https://huggingface.co/learn/agents-course), [Microsoft AI Agents for Beginners](https://github.com/microsoft/ai-agents-for-beginners) |
| Environment, observation, trajectory/rollout, scratchpad, step budget, determinism, grounding | [yoheinakajima/babyagi](https://github.com/yoheinakajima/babyagi), [NirDiamant/GenAI_Agents](https://github.com/NirDiamant/GenAI_Agents), `agent.py` (this folder) | [HF Agents Course](https://huggingface.co/learn/agents-course) |

### 1.2 Agent Patterns / Algorithms (Study Guide section 3)

| Pattern | Code / GitHub | Paper / docs |
|---|---|---|
| **ReAct** (Thought -> Action -> Observation loop) | `agent.py` (`Agent.run`), [NirDiamant/GenAI_Agents](https://github.com/NirDiamant/GenAI_Agents), [langchain-ai/langgraph](https://github.com/langchain-ai/langgraph) | [ReAct paper (Yao et al., 2022)](https://arxiv.org/abs/2210.03629), [HF Agents Course](https://huggingface.co/learn/agents-course) |
| **Plan-and-Execute** (plan first, re-plan on failure) | [yoheinakajima/babyagi](https://github.com/yoheinakajima/babyagi), [NirDiamant/GenAI_Agents](https://github.com/NirDiamant/GenAI_Agents) | [LangGraph docs](https://langchain-ai.github.io/langgraph/), [HF Agents Course](https://huggingface.co/learn/agents-course) |
| Router / dispatch to specialist | [langchain-ai/langgraph](https://github.com/langchain-ai/langgraph), [openai/openai-agents-python](https://github.com/openai/openai-agents-python) | [LangGraph docs](https://langchain-ai.github.io/langgraph/), [OpenAI Agents SDK docs](https://openai.github.io/openai-agents-python/) |
| Chain / prompt chaining (fixed workflow) | [NirDiamant/GenAI_Agents](https://github.com/NirDiamant/GenAI_Agents) | [LangGraph docs](https://langchain-ai.github.io/langgraph/), [Prompt Engineering Guide](https://www.promptingguide.ai) |
| Reflection / **Reflexion** (self-critique + retry) | `multi_agent.py` (critique loop), [NirDiamant/GenAI_Agents](https://github.com/NirDiamant/GenAI_Agents) | [Reflexion paper](https://arxiv.org/abs/2303.11366), [LangGraph docs](https://langchain-ai.github.io/langgraph/) |
| Self-consistency / debate | [microsoft/autogen](https://github.com/microsoft/autogen) | [AutoGen paper](https://arxiv.org/abs/2308.08155), [Microsoft AI Agents for Beginners](https://github.com/microsoft/ai-agents-for-beginners) |
| Orchestrator-workers, hierarchical teams | [crewAIInc/crewAI](https://github.com/crewAIInc/crewAI), [microsoft/autogen](https://github.com/microsoft/autogen), [FoundationAgents/MetaGPT](https://github.com/FoundationAgents/MetaGPT) | [CrewAI docs](https://docs.crewai.com), [MetaGPT paper](https://arxiv.org/abs/2308.00352) |
| **Multi-agent sequential** (Researcher -> Writer -> Critic) | `multi_agent.py` (this folder), [crewAIInc/crewAI](https://github.com/crewAIInc/crewAI), [anthropics/claude-quickstarts](https://github.com/anthropics/claude-quickstarts) | [CrewAI docs](https://docs.crewai.com), [AutoGen docs](https://microsoft.github.io/autogen/) |
| Handoffs (agent -> specialist) | [openai/openai-agents-python](https://github.com/openai/openai-agents-python) | [OpenAI Agents SDK docs](https://openai.github.io/openai-agents-python/), [LangGraph docs](https://langchain-ai.github.io/langgraph/) |
| **Tree of Thoughts** (branch + evaluate) | [NirDiamant/GenAI_Agents](https://github.com/NirDiamant/GenAI_Agents) | [Tree of Thoughts paper](https://arxiv.org/abs/2305.10601) |
| CodeAct (agent writes & runs code as action) | [huggingface/smolagents](https://github.com/huggingface/smolagents), [openinterpreter/openinterpreter](https://github.com/openinterpreter/openinterpreter) | [smolagents docs](https://huggingface.co/docs/smolagents/index), [HF Agents Course](https://huggingface.co/learn/agents-course) |
| Computer-use agent (screenshot -> click/type) | [browser-use/browser-use](https://github.com/browser-use/browser-use), [anthropics/claude-quickstarts](https://github.com/anthropics/claude-quickstarts), [Significant-Gravitas/AutoGPT](https://github.com/Significant-Gravitas/AutoGPT) | [HF Agents Course](https://huggingface.co/learn/agents-course), [Claude Quickstarts](https://github.com/anthropics/claude-quickstarts) |
| Agent loops in minimal code (easiest first read) | [yoheinakajima/babyagi](https://github.com/yoheinakajima/babyagi), [huggingface/smolagents](https://github.com/huggingface/smolagents) | [HF Agents Course](https://huggingface.co/learn/agents-course) |

### 1.3 Tools / Function Calling (Study Guide section 4)

| Concept | Code / GitHub | Docs / guide |
|---|---|---|
| Tool = name + description + argument schema + return value; JSON schema; argument validation; parallel tool calls | `tools.py`, [huggingface/agents-course](https://github.com/huggingface/agents-course), [openai/openai-agents-python](https://github.com/openai/openai-agents-python) | [HF Agents Course](https://huggingface.co/learn/agents-course), [OpenAI Agents SDK docs](https://openai.github.io/openai-agents-python/) |
| Tool description quality / when to use vs not use, tool registry | `tools.py` (`TOOLS`), [huggingface/smolagents](https://github.com/huggingface/smolagents) | [HF Agents Course](https://huggingface.co/learn/agents-course), [smolagents docs](https://huggingface.co/docs/smolagents/index) |
| Safe calculator (AST-based, never `eval`), sandboxing file paths, least privilege | `tools.py` (`safe_calculator`, `_safe_path`), [anthropics/claude-cookbooks](https://github.com/anthropics/claude-cookbooks) | [modelcontextprotocol/servers](https://github.com/modelcontextprotocol/servers), [HF Agents Course](https://huggingface.co/learn/agents-course) |
| Common tool set: calculator, search, code interpreter, files, HTTP API, DB, browser | `tools.py`, [openinterpreter/openinterpreter](https://github.com/openinterpreter/openinterpreter), [browser-use/browser-use](https://github.com/browser-use/browser-use) | [MCP servers (official examples)](https://github.com/modelcontextprotocol/servers), [HF Agents Course](https://huggingface.co/learn/agents-course) |

### 1.4 MCP - Model Context Protocol (Study Guide section 4)

| Concept | Code / GitHub | Docs |
|---|---|---|
| Host, client, server; tools / resources / prompts primitives; stdio & HTTP transports; request flow | [modelcontextprotocol/python-sdk](https://github.com/modelcontextprotocol/python-sdk), [modelcontextprotocol/servers](https://github.com/modelcontextprotocol/servers) | [MCP official site](https://modelcontextprotocol.io), [MCP getting started](https://modelcontextprotocol.io/docs/getting-started/intro) |
| Real MCP servers (filesystem, git, fetch, databases) | [modelcontextprotocol/servers](https://github.com/modelcontextprotocol/servers) | [MCP official site](https://modelcontextprotocol.io) |
| MCP in agent apps (connect tools once, reuse everywhere) | [huggingface/agents-course](https://github.com/huggingface/agents-course) | [HF Agents Course](https://huggingface.co/learn/agents-course), [MCP getting started](https://modelcontextprotocol.io/docs/getting-started/intro) |

### 1.5 Memory (Study Guide section 5)

| Memory type | Code / GitHub | Docs / course |
|---|---|---|
| Short-term / working (messages + scratchpad), context management (truncate/summarize) | `agent.py` (scratchpad), [langchain-ai/langgraph](https://github.com/langchain-ai/langgraph), [NirDiamant/GenAI_Agents](https://github.com/NirDiamant/GenAI_Agents) | [LangGraph docs](https://langchain-ai.github.io/langgraph/), [HF Agents Course](https://huggingface.co/learn/agents-course) |
| Summary / buffer memory | [langchain-ai/langchain-academy](https://github.com/langchain-ai/langchain-academy) | [LangGraph docs](https://langchain-ai.github.io/langgraph/), [LangChain Academy](https://github.com/langchain-ai/langchain-academy) |
| Long-term / semantic memory (vector store retrieval), episodic memory | [yoheinakajima/babyagi](https://github.com/yoheinakajima/babyagi), [NirDiamant/GenAI_Agents](https://github.com/NirDiamant/GenAI_Agents) | [LangGraph docs](https://langchain-ai.github.io/langgraph/), **Project 06** (vector store) |
| Procedural memory (instructions/skills), multi-agent shared state | [langchain-ai/langgraph](https://github.com/langchain-ai/langgraph), [crewAIInc/crewAI](https://github.com/crewAIInc/crewAI) | [LangGraph docs](https://langchain-ai.github.io/langgraph/), [CrewAI docs](https://docs.crewai.com) |

### 1.6 Multi-Agent Systems (Study Guide section 6)

| Concept | Code / GitHub | Docs / paper |
|---|---|---|
| Role specialization (own prompt, tools, goal), critique/revise loop | `multi_agent.py`, [crewAIInc/crewAI](https://github.com/crewAIInc/crewAI), [anthropics/claude-quickstarts](https://github.com/anthropics/claude-quickstarts) | [CrewAI docs](https://docs.crewai.com), [HF Agents Course](https://huggingface.co/learn/agents-course) |
| Shared state / blackboard / state graph, communication, handoffs | [langchain-ai/langgraph](https://github.com/langchain-ai/langgraph), [openai/openai-agents-python](https://github.com/openai/openai-agents-python) | [LangGraph docs](https://langchain-ai.github.io/langgraph/), [OpenAI Agents SDK docs](https://openai.github.io/openai-agents-python/) |
| Group chat / conversations / teams | [microsoft/autogen](https://github.com/microsoft/autogen) | [AutoGen docs](https://microsoft.github.io/autogen/), [AutoGen paper](https://arxiv.org/abs/2308.08155) |
| Software-company style orchestration (SOPs, roles) | [FoundationAgents/MetaGPT](https://github.com/FoundationAgents/MetaGPT) | [MetaGPT paper](https://arxiv.org/abs/2308.00352) |
| Long-running autonomous agents, plugins, sandboxing | [Significant-Gravitas/AutoGPT](https://github.com/Significant-Gravitas/AutoGPT) | [AutoGPT repo](https://github.com/Significant-Gravitas/AutoGPT), [HF Agents Course](https://huggingface.co/learn/agents-course) |
| Many patterns as runnable notebooks (when to use what, costs/risks) | [NirDiamant/GenAI_Agents](https://github.com/NirDiamant/GenAI_Agents) | [Microsoft AI Agents for Beginners](https://github.com/microsoft/ai-agents-for-beginners), [HF Agents Course](https://huggingface.co/learn/agents-course) |

### 1.7 Frameworks & Tooling (Study Guide section 7)

| Framework / Tool | GitHub | Docs |
|---|---|---|
| **LangGraph** (state graph, checkpoints, human-in-the-loop) | [langchain-ai/langgraph](https://github.com/langchain-ai/langgraph) | [LangGraph docs](https://langchain-ai.github.io/langgraph/), [LangChain Academy](https://github.com/langchain-ai/langchain-academy) |
| LangChain (chains, tools, retrievers) | [langchain-ai/langchain](https://github.com/langchain-ai/langchain) | [LangChain RAG tutorial](https://python.langchain.com/docs/tutorials/rag/) |
| CrewAI (role-based crews) | [crewAIInc/crewAI](https://github.com/crewAIInc/crewAI) | [CrewAI docs](https://docs.crewai.com) |
| AutoGen (multi-agent conversations) | [microsoft/autogen](https://github.com/microsoft/autogen) | [AutoGen docs](https://microsoft.github.io/autogen/) |
| OpenAI Agents SDK (handoffs, guardrails, tracing) | [openai/openai-agents-python](https://github.com/openai/openai-agents-python) | [OpenAI Agents SDK docs](https://openai.github.io/openai-agents-python/) |
| smolagents (code-writing agents) | [huggingface/smolagents](https://github.com/huggingface/smolagents) | [smolagents docs](https://huggingface.co/docs/smolagents/index) |
| MCP SDK | [modelcontextprotocol/python-sdk](https://github.com/modelcontextprotocol/python-sdk) | [MCP docs](https://modelcontextprotocol.io/docs/getting-started/intro) |
| Browser / computer-use agents | [browser-use/browser-use](https://github.com/browser-use/browser-use), [anthropics/claude-quickstarts](https://github.com/anthropics/claude-quickstarts) | [HF Agents Course](https://huggingface.co/learn/agents-course) |
| Observability: LangSmith, Langfuse, OpenTelemetry traces | [langchain-ai/langsmith-sdk](https://github.com/langchain-ai/langsmith-sdk), [langfuse/langfuse](https://github.com/langfuse/langfuse) | [LangSmith docs](https://docs.langchain.com/langsmith/home), [Langfuse docs](https://www.langfuse.com/docs) |

### 1.8 Safety & Reliability (Study Guide section 8)

| Risk / Defense | Code / GitHub | Docs / guide |
|---|---|---|
| Prompt injection (from web/retrieved docs), treat tool output as untrusted data | [NVIDIA-NeMo/Guardrails](https://github.com/NVIDIA-NeMo/Guardrails), [guardrails-ai/guardrails](https://github.com/guardrails-ai/guardrails) | [OWASP Top 10 for LLMs - Prompt Injection](https://owasp.org/www-project-top-10-for-large-language-model-applications/), [Dual LLM pattern (Simon Willison)](https://simonwillison.net/2023/Apr/25/dual-llm-pattern/) |
| Tool misuse / sandboxing / path checks / least privilege / dry runs | `tools.py` (`_safe_path`), [anthropics/claude-quickstarts](https://github.com/anthropics/claude-quickstarts) | [MCP docs](https://modelcontextprotocol.io), [MCP servers repo](https://github.com/modelcontextprotocol/servers) |
| Data exfiltration, over-permission, secrets isolation, human-in-the-loop approvals | [Significant-Gravitas/AutoGPT](https://github.com/Significant-Gravitas/AutoGPT) | [OWASP Top 10 for LLMs](https://owasp.org/www-project-top-10-for-large-language-model-applications/), [HF Agents Course](https://huggingface.co/learn/agents-course) |
| Infinite loops / cost budget (`max_steps`, loop detection), retries/timeouts/fallbacks | `agent.py` (`Agent.run`), [NirDiamant/GenAI_Agents](https://github.com/NirDiamant/GenAI_Agents) | [HF Agents Course](https://huggingface.co/learn/agents-course), [LangGraph docs](https://langchain-ai.github.io/langgraph/) |
| Auditability (log thoughts, tool calls, observations, trace ids) | [langfuse/langfuse](https://github.com/langfuse/langfuse), [langchain-ai/langsmith-sdk](https://github.com/langchain-ai/langsmith-sdk) | [Langfuse docs](https://www.langfuse.com/docs), [LangSmith docs](https://docs.langchain.com/langsmith/home) |

### 1.9 Evaluation & Ops (Study Guide section 9)

| Metric / Benchmark | Code / GitHub | Paper / docs |
|---|---|---|
| Task success rate, tool-call accuracy, steps, cost, latency, trajectory eval | [NirDiamant/GenAI_Agents](https://github.com/NirDiamant/GenAI_Agents), [langfuse/langfuse](https://github.com/langfuse/langfuse) | [HF Agents Course](https://huggingface.co/learn/agents-course), [Langfuse docs](https://www.langfuse.com/docs) |
| **SWE-bench** (coding agents) | [SWE-bench/SWE-bench](https://github.com/SWE-bench/SWE-bench) | [SWE-bench site](https://www.swebench.com), [SWE-bench repo](https://github.com/SWE-bench/SWE-bench) |
| **WebArena** (web agents) | - | [WebArena site](https://webarena.dev) |
| **GAIA** (general assistant tasks) | - | [GAIA paper](https://arxiv.org/abs/2311.12983) |
| **tau-bench** (tool-agent-user interaction) | - | [tau-bench paper](https://arxiv.org/abs/2406.12045) |
| Regression suite on every prompt/model/tool change, tracing per request | [promptfoo/promptfoo](https://github.com/promptfoo/promptfoo), [langfuse/langfuse](https://github.com/langfuse/langfuse) | [LangSmith docs](https://docs.langchain.com/langsmith/home), [HF Agents Course](https://huggingface.co/learn/agents-course) |

### 1.10 How Our Code Maps to Concepts (Study Guide section 10)

| File / symbol | Concept | Reference to read next |
|---|---|---|
| `tools.py: TOOLS` | Tool registry + schema | [HF Agents Course](https://huggingface.co/learn/agents-course), [OpenAI Agents SDK docs](https://openai.github.io/openai-agents-python/) |
| `tools.py: safe_calculator` | AST-safe tool (no `eval`) | [smolagents docs](https://huggingface.co/docs/smolagents/index), [HF Agents Course](https://huggingface.co/learn/agents-course) |
| `tools.py: _safe_path` | Sandboxing file tools | [MCP servers](https://github.com/modelcontextprotocol/servers), [OWASP Top 10 for LLMs](https://owasp.org/www-project-top-10-for-large-language-model-applications/) |
| `agent.py: RuleBasedPlanner` | Deterministic offline planner | [babyagi](https://github.com/yoheinakajima/babyagi), [GenAI_Agents](https://github.com/NirDiamant/GenAI_Agents) |
| `agent.py: LLMPlanner` | JSON ReAct planner via LLM | [ReAct paper](https://arxiv.org/abs/2210.03629), [OpenAI Cookbook](https://github.com/openai/openai-cookbook) |
| `agent.py: Agent.run` | ReAct loop + scratchpad + max steps | [ReAct paper](https://arxiv.org/abs/2210.03629), [HF Agents Course](https://huggingface.co/learn/agents-course) |
| `multi_agent.py` | Role specialization + critique/revise loop | [CrewAI docs](https://docs.crewai.com), [MetaGPT paper](https://arxiv.org/abs/2308.00352), [Reflexion paper](https://arxiv.org/abs/2303.11366) |

### 1.11 Common Mistakes & Self-test (Study Guide sections 11-12)

| Topic | Reference |
|---|---|
| Common mistakes (guessing tool results, huge outputs, no max steps, overlapping tools, unhandled tool exceptions, trusting retrieved text, no approval, over-engineering multi-agent, hardcoded secrets) | [HF Agents Course](https://huggingface.co/learn/agents-course), [Microsoft AI Agents for Beginners](https://github.com/microsoft/ai-agents-for-beginners), [OWASP Top 10 for LLMs](https://owasp.org/www-project-top-10-for-large-language-model-applications/) |
| Self-test (ReAct pseudocode, tool schema design, MCP primitives, planner comparison, memory, injection defenses, agent evaluation) | [HF Agents Course](https://huggingface.co/learn/agents-course), [ReAct paper](https://arxiv.org/abs/2210.03629), [MCP docs](https://modelcontextprotocol.io/docs/getting-started/intro) |

---

## 2. WHOLE-PROJECT GITHUB REPOS (Beginner -> Intermediate -> Advanced)

| Level | Repo | என்ன படிக்கணும் |
|---|---|---|
| Beginner | [huggingface/agents-course](https://github.com/huggingface/agents-course) | Official HF Agents course: what is an agent, tool use, ReAct, frameworks, final project |
| Beginner | [microsoft/ai-agents-for-beginners](https://github.com/microsoft/ai-agents-for-beginners) | 10+ lesson course: agent design patterns, tool use, multi-agent, memory, safety |
| Beginner | [yoheinakajima/babyagi](https://github.com/yoheinakajima/babyagi) | Tiny task-loop agent: a complete agent loop in very few lines |
| Beginner | [langchain-ai/langchain-academy](https://github.com/langchain-ai/langchain-academy) | LangGraph course notebooks: agent state, graphs, memory, human-in-the-loop |
| Beginner | [NirDiamant/GenAI_Agents](https://github.com/NirDiamant/GenAI_Agents) | Many agent patterns as notebooks: ReAct, tool calling, multi-agent, planning, memory |
| Intermediate | [modelcontextprotocol/python-sdk](https://github.com/modelcontextprotocol/python-sdk) | Official MCP Python SDK: build MCP servers/clients |
| Intermediate | [modelcontextprotocol/servers](https://github.com/modelcontextprotocol/servers) | Official MCP example servers: filesystem, git, fetch, databases |
| Intermediate | [langchain-ai/langgraph](https://github.com/langchain-ai/langgraph) | Stateful agent graphs: loops, conditional edges, checkpointing, multi-agent teams |
| Intermediate | [microsoft/autogen](https://github.com/microsoft/autogen) | Multi-agent framework: agent conversations, group chat, tool use |
| Intermediate | [crewAIInc/crewAI](https://github.com/crewAIInc/crewAI) | Role-based multi-agent: researcher/writer/critic teams (same as `multi_agent.py`) |
| Intermediate | [openai/openai-agents-python](https://github.com/openai/openai-agents-python) | OpenAI Agents SDK: handoffs, guardrails, sessions, tracing |
| Intermediate | [huggingface/smolagents](https://github.com/huggingface/smolagents) | Minimal code-writing agents library |
| Intermediate | [browser-use/browser-use](https://github.com/browser-use/browser-use) | Browser automation agent: computer-use style actions |
| Advanced | [FoundationAgents/MetaGPT](https://github.com/FoundationAgents/MetaGPT) | Agent "software company": advanced multi-agent orchestration |
| Advanced | [Significant-Gravitas/AutoGPT](https://github.com/Significant-Gravitas/AutoGPT) | Autonomous agent platform: long-running autonomy, plugins, sandboxing |
| Advanced | [anthropics/claude-quickstarts](https://github.com/anthropics/claude-quickstarts) | Official quickstarts: computer-use agent demo, tool-use patterns |
| Advanced | [SWE-bench/SWE-bench](https://github.com/SWE-bench/SWE-bench) | Benchmark for coding agents |
| Advanced | [langfuse/langfuse](https://github.com/langfuse/langfuse) | LLM/agent observability & tracing |

---

## 3. OTHER SOURCES

- **MCP official docs:** https://modelcontextprotocol.io | Getting started: https://modelcontextprotocol.io/docs/getting-started/intro
- **Hugging Face Agents Course:** https://huggingface.co/learn/agents-course
- **Prompt guide (agent patterns):** https://github.com/dair-ai/Prompt-Engineering-Guide | https://www.promptingguide.ai
- **OWASP Top 10 for LLM Applications:** https://owasp.org/www-project-top-10-for-large-language-model-applications/
- **Dual LLM pattern (prompt injection defense):** https://simonwillison.net/2023/Apr/25/dual-llm-pattern/
- **DeepLearning.AI short courses:** https://www.deeplearning.ai/short-courses/ (search "AI agents", "LangGraph")
- **Papers:** [ReAct](https://arxiv.org/abs/2210.03629) | [Reflexion](https://arxiv.org/abs/2303.11366) | [Toolformer](https://arxiv.org/abs/2302.04761) | [Tree of Thoughts](https://arxiv.org/abs/2305.10601) | [Chain-of-Thought](https://arxiv.org/abs/2201.11903) | [AutoGen](https://arxiv.org/abs/2308.08155) | [MetaGPT](https://arxiv.org/abs/2308.00352) | [GAIA](https://arxiv.org/abs/2311.12983) | [tau-bench](https://arxiv.org/abs/2406.12045)
- **Benchmarks:** [SWE-bench](https://www.swebench.com) | [WebArena](https://webarena.dev)
- **Framework docs:** [LangGraph](https://langchain-ai.github.io/langgraph/) | [AutoGen](https://microsoft.github.io/autogen/) | [CrewAI](https://docs.crewai.com) | [OpenAI Agents SDK](https://openai.github.io/openai-agents-python/) | [smolagents](https://huggingface.co/docs/smolagents/index) | [LangSmith](https://docs.langchain.com/langsmith/home) | [Langfuse](https://www.langfuse.com/docs)

---

## 4. WHAT TO LOOK FOR IN REFERENCE CODE
1. The agent loop: plan -> tool call -> observation -> repeat -> stop condition.
2. Tool schema/description quality and JSON argument parsing.
3. Memory: scratchpad vs summary memory vs vector-store long-term memory.
4. Error handling: tool errors returned as observations; max step limits.
5. Sandboxing & permissions for file/shell/browser tools; human approval steps.
6. Tracing: every thought/action/observation logged for debugging.

## 5. FIND MORE YOURSELF
- GitHub search: `react agent from scratch python`, `mcp server example`, `multi agent crewai`, `langgraph agent tutorial`, `smolagents example`
- Hugging Face Spaces: search "agent" demos
