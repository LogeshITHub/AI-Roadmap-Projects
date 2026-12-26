"""Project 08 (Part 2) - ReAct Agent with tool use
================================================
The agent loop:
  1. Planner looks at the task + scratchpad and decides:
       {"thought": ..., "tool": ..., "args": {...}}   -> call a tool
       {"thought": ..., "finish": "..."}              -> final answer
  2. Agent runs the tool, gets an observation, appends it to the scratchpad
  3. Repeat until finish or max_steps

Planners:
  RuleBasedPlanner - offline, no API key needed (used by default)
  LLMPlanner       - uses OpenAI JSON mode if OPENAI_API_KEY is set

Run: python agent.py
"""

import json
import os
import re

from tools import TOOLS, call_tool

DEMO_TASKS = [
    "What is 23 * 7 + 100?",
    "What is the weather in Chennai?",
    "Explain how RAG works.",
    "Read ai_notes.md and count the words.",
    "Search for agentic AI and write the result to a file.",
]


def extract_expression(text: str):
    """Find a math expression like '23 * 7 + 100' inside a sentence."""
    best = ""
    for match in re.findall(r"[0-9+\-*/().\s]+", text):
        candidate = match.strip()
        if (any(ch.isdigit() for ch in candidate)
                and any(op in candidate for op in "+-*/")
                and len(candidate) > len(best)):
            best = candidate
    return best or None


# ------------------------------------------------------------
# PLANNER 1: offline rule-based (deterministic, always works)
# ------------------------------------------------------------
class RuleBasedPlanner:
    """Tiny hand-written planner so the agent loop works without any LLM."""

    @staticmethod
    def _finish(scratchpad):
        answer = scratchpad[-1]["observation"] if scratchpad else "I could not find an answer."
        return {"thought": "I have the information needed.", "finish": answer}

    def decide(self, task: str, scratchpad: list) -> dict:
        t = task.lower()
        step = len(scratchpad)

        # weather task (single tool)
        if any(word in t for word in ["weather", "temperature", "climate"]):
            if step == 0:
                city = next(
                    (c for c in ["Chennai", "Bangalore", "Mumbai", "Delhi"] if c.lower() in t),
                    task.replace("?", "").split()[-1],
                )
                return {"thought": "I need weather data for the city.",
                        "tool": "get_weather", "args": {"city": city}}
            return self._finish(scratchpad)

        # multi-step: read a file, then count words
        if "count" in t and "word" in t:
            if step == 0:
                return {"thought": "First I should read the file.",
                        "tool": "read_file", "args": {"path": "ai_notes.md"}}
            if step == 1:
                return {"thought": "Now I can count the words in the text.",
                        "tool": "word_count", "args": {"text": scratchpad[-1]["observation"]}}
            return self._finish(scratchpad)

        # multi-step: search knowledge, then write it to a file
        if "write" in t and "file" in t:
            if step == 0:
                return {"thought": "First search the knowledge base for material.",
                        "tool": "search_knowledge",
                        "args": {"query": "agentic ai tools planning"}}
            if step == 1:
                return {"thought": "Now write the found material to a sandbox file.",
                        "tool": "write_file",
                        "args": {"path": "summary.txt", "content": scratchpad[-1]["observation"]}}
            return self._finish(scratchpad)

        # math task
        expression = extract_expression(task)
        if expression:
            if step == 0:
                return {"thought": "This is a calculation; use the calculator tool.",
                        "tool": "calculator", "args": {"expression": expression}}
            return self._finish(scratchpad)

        # default: search the knowledge base once, then finish
        if step == 0:
            return {"thought": "Let me search my local knowledge base.",
                    "tool": "search_knowledge", "args": {"query": task}}
        return self._finish(scratchpad)


# ------------------------------------------------------------
# PLANNER 2: real LLM planner (OpenAI JSON mode, optional)
# ------------------------------------------------------------
class LLMPlanner:
    """Asks an LLM to output the next step as JSON (ReAct text protocol)."""

    def __init__(self):
        from openai import OpenAI
        self.client = OpenAI(api_key=os.environ["OPENAI_API_KEY"])
        self.model = os.environ.get("OPENAI_MODEL", "gpt-4o-mini")

    def decide(self, task: str, scratchpad: list) -> dict:
        tool_schema = {
            name: {"description": meta["description"], "args": meta["args"]}
            for name, meta in TOOLS.items()
        }
        system = (
            "You are a ReAct-style AI agent. Decide the next single step.\n"
            f"Available tools (name -> description, args): {json.dumps(tool_schema)}\n"
            "Reply with ONLY valid JSON, one of:\n"
            '  {"thought": "...", "tool": "tool_name", "args": {...}}   to call a tool\n'
            '  {"thought": "...", "finish": "final answer"}             to finish\n'
            "Use only information from the scratchpad observations. Never invent tool results."
        )
        user = f"Task: {task}\n\nScratchpad so far:\n{json.dumps(scratchpad, indent=2)}"
        response = self.client.chat.completions.create(
            model=self.model,
            temperature=0,
            response_format={"type": "json_object"},
            messages=[
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
        )
        return json.loads(response.choices[0].message.content)


# ------------------------------------------------------------
# THE AGENT LOOP
# ------------------------------------------------------------
class Agent:
    def __init__(self, planner, max_steps: int = 6, verbose: bool = True):
        self.planner = planner
        self.max_steps = max_steps
        self.verbose = verbose
        self.last_scratchpad = []

    def run(self, task: str) -> str:
        scratchpad = []
        self.last_scratchpad = scratchpad

        for step in range(1, self.max_steps + 1):
            decision = self.planner.decide(task, scratchpad)

            # Finish: we have the final answer
            if "finish" in decision:
                if self.verbose:
                    print(f"  Thought: {decision.get('thought', '')}")
                    print(f"  Final Answer: {decision['finish']}")
                return decision["finish"]

            tool_name = decision.get("tool")
            args = decision.get("args", {}) or {}

            if self.verbose:
                print(f"  [step {step}] Thought: {decision.get('thought', '')}")
                print(f"  [step {step}] Action: {tool_name}({args})")

            observation = call_tool(tool_name, args)

            if self.verbose:
                preview = observation if len(observation) <= 240 else observation[:240] + "..."
                print(f"  [step {step}] Observation: {preview}")

            scratchpad.append({
                "step": step,
                "tool": tool_name,
                "args": args,
                "observation": observation,
            })

        return f"Stopped: reached max_steps={self.max_steps} without a final answer."


def make_planner():
    if os.environ.get("OPENAI_API_KEY"):
        try:
            planner = LLMPlanner()
            print("Planner: OpenAI LLM planner (JSON ReAct)")
            return planner
        except Exception as exc:
            print(f"Could not start LLM planner ({exc}); using offline rule-based planner.")
    else:
        print("Planner: offline rule-based planner  (set OPENAI_API_KEY to use an LLM planner)")
    return RuleBasedPlanner()


def main():
    agent = Agent(make_planner())
    for i, task in enumerate(DEMO_TASKS, start=1):
        print("\n" + "=" * 66)
        print(f"TASK {i}: {task}")
        print("=" * 66)
        answer = agent.run(task)
        print(f"  -> steps used: {len(agent.last_scratchpad)}")
    print("\nDone. Next: run multi_agent.py for the multi-agent team.")


if __name__ == "__main__":
    main()
