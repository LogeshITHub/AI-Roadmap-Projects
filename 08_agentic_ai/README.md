# Project 08 - ReAct Agent + Multi-Agent Team (Agentic AI)

> Visual overview: **[FLOWCHART.png](FLOWCHART.png)** (whole topic in one image) | Full study material: **[STUDY_GUIDE.md](STUDY_GUIDE.md)** (all concepts, algorithms, techniques) | Concept-by-concept references & reference projects: **[REFERENCES.md](REFERENCES.md)**

**Goal:** Build an AI agent from scratch that thinks, calls tools, observes results and finishes a task -
then build a 3-agent team (Researcher -> Writer -> Critic) that collaborates. Works **offline** with a rule-based planner, and can use a real LLM planner if you set `OPENAI_API_KEY`.

## Concepts covered
### Part 1 - `tools.py`: the tool layer
- Tool registry (name, description, argument schema, function)
- **Function calling / tool use** concept: model picks a tool + JSON args
- Safe calculator with `ast` (no `eval` injection)
- Sandboxed file read/write (path traversal blocked)
- Mock API tool (weather) and local knowledge search
- Error strings returned as observations (never crash the agent)

### Part 2 - `agent.py`: the agent loop
- **ReAct loop:** Thought -> Action (tool call) -> Observation -> repeat
- **Scratchpad / memory:** all past steps are passed to the planner
- Planner interface: `RuleBasedPlanner` (offline) vs `LLMPlanner` (OpenAI JSON mode)
- Multi-step tasks (e.g., read file -> count words)
- `max_steps` safety limit (prevents infinite loops)
- Error handling and unknown tool handling

### Part 3 - `multi_agent.py`: multi-agent collaboration
- Role specialization: Researcher, Writer, Critic
- Shared state (notes -> draft -> review)
- **Critique + revision loop** until the Critic approves
- Saving the final report to `outputs/report.md`

### Concepts explained in README (no code needed)
- **MCP (Model Context Protocol):** client-server standard so any AI app can use any tool server (tools, resources, prompts)
- Agent memory: short-term (context) vs long-term (vector store)
- Safety: sandboxing, logging, human approval, step limits

## Files
- `tools.py` - tool registry + safe tools
- `agent.py` - ReAct agent + demo tasks
- `multi_agent.py` - Researcher/Writer/Critic pipeline
- `sandbox/ai_notes.md` - sandboxed file the agent can read
- `requirements.txt` (empty - offline mode uses standard library only)

## How to run
```powershell
python agent.py            # runs 5 demo tasks, prints Thought/Action/Observation
python multi_agent.py      # runs the multi-agent team, saves outputs/report.md

# optional: real LLM planner
pip install openai
$env:OPENAI_API_KEY="sk-..."
python agent.py
```

## Example trace (offline)
```
TASK 1: What is 23 * 7 + 100?
Thought: Use the calculator tool.
Action: calculator({'expression': '23 * 7 + 100'})
Observation: 261
Thought: I have the information needed.
Final Answer: 261
```

## About MCP (Model Context Protocol)
- Problem: every AI app writes custom integration code for every tool.
- MCP is an **open standard** (client-server):
  - **MCP server** exposes tools, resources and prompts (e.g., a database server, a filesystem server, a GitHub server).
  - **MCP client** (the AI app) connects, discovers what is available, and calls it.
- In this project, `TOOLS` is a mini version of the same idea: a registry of named tools with descriptions and arguments.
- Real-world flow: your agent connects to MCP servers for files, databases, browsers, etc. without custom glue code per tool.

## Your Turn
1. Add a new tool `reverse_text(text)` and a demo task that uses it. Register it in `TOOLS`.
2. Add a `time` tool that returns the current date/time.
3. Make the offline planner handle "read ai_notes.md and summarize it".
4. Add a `max_tool_calls_per_task` cost log (print number of steps per task).
5. Add a 4th agent: `FactCheckerAgent` that verifies claims against the knowledge base.
6. With an API key, test `LLMPlanner` on the same tasks and compare tool-choice accuracy.

## Interview questions
- What is the difference between a chatbot and an agent?
- Why must tools return errors as text instead of raising exceptions inside the loop?
- What is prompt injection and how can it affect tool-using agents?
- How does MCP differ from plain function calling?
- When is multi-agent better than one agent? When is it worse?
