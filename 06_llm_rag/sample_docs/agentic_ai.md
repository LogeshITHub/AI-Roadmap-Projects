# Agentic AI: Agents, Tools and Protocols

## What is an AI Agent
An AI agent is a system where a large language model plans steps, calls tools, observes the results and repeats until a task is finished.
Unlike a simple chatbot that only replies with text, an agent can take actions in the world through tools.
An agent usually has a goal, a planning loop, a set of tools and some memory.

## The ReAct Loop
ReAct means Reasoning plus Acting. In each step the agent writes a thought, chooses an action (a tool call) and receives an observation.
The thought, action and observation are added to a scratchpad that is passed back to the model on the next step.
Common tools include a calculator, a web search tool, a file reader, a code interpreter and an API caller.

## Function Calling and Tool Use
Function calling is a structured way for a model to request a tool call. The developer describes each tool with a name, a description and a JSON schema for its arguments.
The model returns a structured JSON object naming the tool and its arguments. The developer executes the tool and sends the observation back to the model.
Tool descriptions matter a lot: a clear description and argument schema make the agent choose the right tool more reliably.

## MCP - Model Context Protocol
Model Context Protocol (MCP) is an open standard that defines how AI applications connect to external tools and data sources.
MCP uses client-server architecture. An MCP server exposes tools, resources and prompts. An MCP client, such as an AI assistant, connects to the server and discovers what it offers.
The goal of MCP is to avoid writing custom integrations for every tool and every AI application.
With MCP an agent can connect to databases, file systems, code repositories and web services through a common interface.

## Memory in Agents
Short-term memory is the current conversation and scratchpad inside the context window.
Long-term memory stores important facts in a database or vector store so the agent can recall them in future sessions.
Summarization compresses old conversation turns to fit inside the context limit.

## Multi-Agent Systems
A multi-agent system uses several agents with different roles that collaborate on one task.
For example a researcher agent gathers facts, a writer agent drafts the report and a critic agent reviews it and requests changes.
Multi-agent designs can improve quality and division of labour, but they also cost more tokens and add coordination complexity.

## Safety and Sandboxing
Agents that execute code or touch files should run in a sandbox with limited permissions.
File access should be restricted to a specific folder. Dangerous shell commands should be blocked.
Every tool call should be logged and important actions should require human approval.

## Evaluation and Challenges
Agent evaluation measures task success rate, number of steps, tool-call accuracy and cost per task.
Common challenges are loops where the agent repeats the same action, wrong tool selection, context overflow and error propagation across steps.
Good agents have a maximum step limit, clear error messages from tools and fallback strategies.
