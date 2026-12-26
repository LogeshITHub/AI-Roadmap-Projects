# AI Notes (sandbox file)

An AI agent is a system where a large language model plans steps, calls tools, observes results and repeats until the task is complete.

The ReAct loop means reasoning plus acting. Each step the agent writes a thought, chooses a tool action and receives an observation. The scratchpad stores all previous steps as memory.

Tool use lets an agent calculate, search, read files, write files and call APIs. Each tool needs a clear name, description and argument schema so the model can choose it correctly.

Retrieval-Augmented Generation, or RAG, retrieves relevant document chunks and adds them to the prompt. This grounds the answer in sources and reduces hallucination.

Model Context Protocol, or MCP, is an open standard for connecting AI applications to external tools and data through a client-server architecture.

A multi-agent system uses several agents with different roles. A researcher gathers facts, a writer drafts the report and a critic reviews the result and asks for improvements.
