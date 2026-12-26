"""Project 08 (Part 1) - Tool registry for the mini agent
=======================================================
Every tool = a Python function + a description + argument names.
The agent sees the description (like a real function-calling schema) and chooses a tool.

Tools:
  calculator        safe math expression evaluator (ast based, no eval)
  search_knowledge  tiny local knowledge base (keyword overlap search)
  read_file         read a file from the sandbox/ folder only
  write_file        write a file in the sandbox/ folder only
  word_count        count words and characters in text
  get_weather       mock weather API (pretend external service)
"""

import ast
import operator
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent
SANDBOX = (ROOT / "sandbox").resolve()
SANDBOX.mkdir(exist_ok=True)


# ------------------------------------------------------------
# SAFE CALCULATOR
# ------------------------------------------------------------
_BIN_OPS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.Pow: operator.pow,
    ast.Mod: operator.mod,
    ast.FloorDiv: operator.floordiv,
}
_UNARY_OPS = {ast.UAdd: operator.pos, ast.USub: operator.neg}


def safe_calculator(expression: str) -> str:
    """Evaluate a math expression safely (only + - * / ** % // and numbers)."""
    def _eval(node):
        if isinstance(node, ast.Expression):
            return _eval(node.body)
        if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
            return node.value
        if isinstance(node, ast.BinOp):
            if type(node.op) not in _BIN_OPS:
                raise ValueError("Unsupported operator")
            return _BIN_OPS[type(node.op)](_eval(node.left), _eval(node.right))
        if isinstance(node, ast.UnaryOp):
            if type(node.op) not in _UNARY_OPS:
                raise ValueError("Unsupported unary operator")
            return _UNARY_OPS[type(node.op)](_eval(node.operand))
        raise ValueError("Unsupported expression")

    try:
        tree = ast.parse(expression, mode="eval")
        return str(_eval(tree))
    except Exception as exc:
        return f"Error: {exc}"


# ------------------------------------------------------------
# LOCAL KNOWLEDGE BASE (pretend search API)
# ------------------------------------------------------------
KNOWLEDGE = {
    "agent": (
        "An AI agent is a system where an LLM plans steps, calls tools, observes the results "
        "and repeats until a task is finished. Agentic AI systems can take actions through "
        "tools like calculators, search, code and file access. Planning and memory make "
        "agents more capable than a simple chatbot."
    ),
    "transformer": (
        "A transformer is a neural network architecture based on self-attention. Attention lets "
        "each token weigh the relevance of other tokens. GPT models are decoder-only transformers "
        "trained to predict the next token."
    ),
    "rag": (
        "Retrieval-Augmented Generation retrieves relevant chunks from documents using embeddings "
        "and cosine similarity, then puts them into the prompt so the LLM answers from real sources. "
        "RAG reduces hallucinations because the answer is grounded in retrieved context."
    ),
    "mcp": (
        "Model Context Protocol is an open standard with client-server architecture that lets AI "
        "applications connect to external tools and data sources in a uniform way. An MCP server "
        "exposes tools, resources and prompts; an MCP client discovers and calls them."
    ),
    "diffusion": (
        "Diffusion models generate data by learning to reverse a gradual noising process. A noise "
        "predictor is trained to estimate the noise added at each timestep, then sampling denoises "
        "from pure Gaussian noise step by step."
    ),
    "rlhf": (
        "Reinforcement Learning from Human Feedback trains a reward model on human preference pairs, "
        "then optimizes the language model policy to maximize the reward while staying close to the "
        "original model. DPO is a simpler direct preference optimization alternative."
    ),
    "planning": (
        "Planning in agents means breaking a goal into steps, choosing tools for each step and "
        "checking observations before deciding the next action. Good planning avoids loops and "
        "uses tools efficiently."
    ),
}


def search_knowledge(query: str) -> str:
    """Find the 2 most relevant knowledge entries by word overlap."""
    q_lower = query.lower()
    q_words = set(re.findall(r"[a-z]+", q_lower))
    scored = []
    for key, text in KNOWLEDGE.items():
        words = set(re.findall(r"[a-z]+", (key + " " + text).lower()))
        overlap = len(q_words & words)
        if key in q_lower:
            overlap += 2
        if overlap > 0:
            scored.append((overlap, key, text))
    if not scored:
        return "No matching knowledge found in the local knowledge base."
    scored.sort(key=lambda item: item[0], reverse=True)
    return "\n".join(f"- {key}: {text}" for _score, key, text in scored[:2])


# ------------------------------------------------------------
# SANDBOXED FILE TOOLS
# ------------------------------------------------------------
def _safe_path(path: str) -> Path:
    candidate = (SANDBOX / path).resolve()
    if candidate != SANDBOX and SANDBOX not in candidate.parents:
        raise ValueError("access denied: path must stay inside sandbox/")
    return candidate


def read_file(path: str) -> str:
    try:
        p = _safe_path(path)
    except ValueError as exc:
        return f"Error: {exc}"
    if not p.is_file():
        return f"Error: file not found in sandbox: {path}"
    return p.read_text(encoding="utf-8")


def write_file(path: str, content: str) -> str:
    try:
        p = _safe_path(path)
    except ValueError as exc:
        return f"Error: {exc}"
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(content, encoding="utf-8")
    return f"Wrote {len(content)} characters to sandbox/{path}"


# ------------------------------------------------------------
# MISC TOOLS
# ------------------------------------------------------------
def word_count(text: str) -> str:
    words = re.findall(r"\S+", text)
    return f"Word count: {len(words)}, character count: {len(text)}"


def get_weather(city: str) -> str:
    """Pretend external weather API."""
    fake = {
        "chennai": "32C, humid, partly cloudy",
        "bangalore": "26C, pleasant, light breeze",
        "mumbai": "30C, humid, scattered showers",
        "delhi": "28C, hazy",
    }
    return fake.get(city.lower().strip(), f"No weather data for {city} (mock tool)")


# ------------------------------------------------------------
# TOOL REGISTRY (name -> metadata + function)
# ------------------------------------------------------------
TOOLS = {
    "calculator": {
        "fn": safe_calculator,
        "description": "Evaluate a math expression, e.g. '23 * 7 + 100'.",
        "args": ["expression"],
    },
    "search_knowledge": {
        "fn": search_knowledge,
        "description": "Search the local knowledge base about AI concepts.",
        "args": ["query"],
    },
    "read_file": {
        "fn": read_file,
        "description": "Read a text file from the sandbox folder.",
        "args": ["path"],
    },
    "write_file": {
        "fn": write_file,
        "description": "Write text content to a file inside the sandbox folder.",
        "args": ["path", "content"],
    },
    "word_count": {
        "fn": word_count,
        "description": "Count words and characters in the given text.",
        "args": ["text"],
    },
    "get_weather": {
        "fn": get_weather,
        "description": "Get the current weather for a city (mock API).",
        "args": ["city"],
    },
}


def call_tool(name: str, args: dict) -> str:
    """Execute a tool by name with a dict of arguments; always returns a string."""
    meta = TOOLS.get(name)
    if meta is None:
        return f"Error: unknown tool '{name}'. Available: {list(TOOLS)}"
    try:
        return str(meta["fn"](**args))
    except TypeError as exc:
        return f"Error: bad arguments for {name} (expected {meta['args']}): {exc}"
    except Exception as exc:
        return f"Error while running {name}: {exc}"
