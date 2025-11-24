#!/usr/bin/env python3
"""
Multi-Tool ReAct Agent (Single-File Project)

Features:
- ReAct-style reasoning (Thought / Action / Observation / Final Answer)
- Multiple tools:
    - search_docs: small in-memory knowledge base
    - calculator: safe math expressions
    - now: current date/time (UTC or local)
    - unit_convert: basic length & temperature conversions
- OpenRouter + Mistral model backend
- Conversation memory between turns
- Basic safety:
    - max reasoning steps
    - protection against repeated tool calls
    - simple input validation
- CLI:
    - Interactive chat mode
    - One-shot question mode

This is designed to be:
- Small enough to read in one sitting
- Structured enough to look "industry-like" on a resume/GitHub
"""

import dataclasses
from dataclasses import dataclass
from datetime import datetime, timezone
import math
import re
import sys
from typing import Callable, Dict, List, Optional, Tuple

import requests


from dotenv import load_dotenv
import os
load_dotenv()


# ==================== CONFIG ====================

OPENROUTER_API_KEY = os.getenv('OPENROUTER_API_KEY')
MODEL_NAME = "openai/gpt-oss-20b:free"

OPENROUTER_URL = "https://openrouter.ai/api/v1/chat/completions"
HEADERS = {
    "Authorization": f"Bearer {OPENROUTER_API_KEY}",
    "Content-Type": "application/json",
    "HTTP-Referer": "https://github.com/your-username/your-repo",  # optional but recommended
    "X-Title": "Multi-Tool ReAct Agent Demo",
}


# ==================== TOOLING LAYER ====================

@dataclass
class Tool:
    """Represents a callable tool that the LLM can use."""
    name: str
    description: str
    usage: str
    func: Callable[[str], str]


def tool_search_docs(query: str) -> str:
    """
    Simple in-memory search over a tiny 'knowledge base'.
    In a real system, this would query a vector DB or search API.
    """
    kb = {
        "capital of france": "The capital of France is Paris.",
        "capital of japan": "The capital of Japan is Tokyo.",
        "author of pride and prejudice": "Pride and Prejudice was written by Jane Austen.",
        "python": "Python is a high-level, interpreted programming language.",
        "react": "ReAct is a prompting framework combining reasoning (Thought) and action (tool use).",
    }

    key = query.strip().lower()
    return kb.get(key, "No result found in the documentation database.")


def tool_calculator(expression: str) -> str:
    """
    Safely evaluate a basic math expression like '2 + 3*4'.
    We deliberately restrict allowed characters.
    """
    allowed_chars = "0123456789+-*/().% **"  # include space and **
    for ch in expression:
        if ch not in allowed_chars:
            return "Error: expression contains invalid characters."

    try:
        # ⚠️ still use eval, but with no builtins and restricted globals
        result = eval(expression, {"__builtins__": {}}, {})
        return str(result)
    except Exception as e:
        return f"Error evaluating expression: {e}"


def tool_now(arg: str) -> str:
    """
    Return current date/time.

    Expected arg examples:
    - "" or "utc" -> current UTC
    - "local" -> local time (naive)
    - "date" -> only date (UTC)
    """
    now_utc = datetime.now(timezone.utc)
    arg = arg.strip().lower()

    if arg in ("", "utc"):
        return now_utc.isoformat()
    if arg == "local":
        # naive local time (no timezone info)
        return datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    if arg == "date":
        return now_utc.strftime("%Y-%m-%d")

    return f"Unsupported argument for now(): {arg!r}. Use '', 'utc', 'local', or 'date'."


def tool_unit_convert(arg: str) -> str:
    """
    Very simple unit conversion tool.

    Expected format in arg (model will be guided to this):
        "<value> <from_unit> to <to_unit>"

    Supported:
        Length: m, km, cm, mm, in, ft
        Temperature: c, f
    """
    text = arg.strip().lower()
    if " to " not in text:
        return "Error: expected format '<value> <from_unit> to <to_unit>'."

    left, to_unit = text.split(" to ", 1)
    parts = left.split()
    if len(parts) != 2:
        return "Error: expected format '<value> <from_unit> to <to_unit>'."

    value_str, from_unit = parts
    try:
        value = float(value_str)
    except ValueError:
        return f"Error: could not parse numeric value '{value_str}'."

    from_unit = from_unit.strip()
    to_unit = to_unit.strip()

    # Length conversions via meters
    length_units = {
        "mm": 0.001,
        "cm": 0.01,
        "m": 1.0,
        "km": 1000.0,
        "in": 0.0254,
        "ft": 0.3048,
    }

    # Temperature conversions: c <-> f
    def convert_temp(val: float, fu: str, tu: str) -> Optional[float]:
        fu = fu.lower()
        tu = tu.lower()
        if fu == "c" and tu == "f":
            return val * 9.0 / 5.0 + 32.0
        if fu == "f" and tu == "c":
            return (val - 32.0) * 5.0 / 9.0
        if fu == tu and fu in ("c", "f"):
            return val
        return None

    # Temperature case
    if from_unit in ("c", "f") or to_unit in ("c", "f"):
        result = convert_temp(value, from_unit, to_unit)
        if result is None:
            return f"Unsupported temperature conversion: {from_unit} to {to_unit}."
        return f"{value} {from_unit} = {result:.2f} {to_unit}"

    # Length case
    if from_unit in length_units and to_unit in length_units:
        meters = value * length_units[from_unit]
        converted = meters / length_units[to_unit]
        return f"{value} {from_unit} = {converted:.4f} {to_unit}"

    return f"Unsupported conversion: {from_unit} to {to_unit}."


def build_tool_registry() -> Dict[str, Tool]:
    """Register all tools in a single place."""
    return {
        "search_docs": Tool(
            name="search_docs",
            description="Searches a small in-memory documentation knowledge base.",
            usage='search_docs("query about a fact or concept")',
            func=tool_search_docs,
        ),
        "calculator": Tool(
            name="calculator",
            description="Evaluates basic math expressions using +, -, *, /, %, and parentheses.",
            usage='calculator("2 + 3 * 4")',
            func=tool_calculator,
        ),
        "now": Tool(
            name="now",
            description="Returns current date/time. Use argument '', 'utc', 'local', or 'date'.",
            usage='now("utc")',
            func=tool_now,
        ),
        "unit_convert": Tool(
            name="unit_convert",
            description="Converts between basic units. Format: '<value> <from_unit> to <to_unit>'.",
            usage='unit_convert("2.5 km to m")',
            func=tool_unit_convert,
        ),
    }


# ==================== LLM / OPENROUTER CLIENT ====================

def call_openrouter(prompt: str) -> str:
    """
    Call OpenRouter with a single user message containing the full prompt.

    We use chat/completions, but treat the entire ReAct scratchpad as the
    content of the user message.
    """
    payload = {
        "model": MODEL_NAME,
        "messages": [
            {"role": "user", "content": prompt}
        ],
        "temperature": 0.2,
    }

    resp = requests.post(OPENROUTER_URL, headers=HEADERS, json=payload, timeout=60)
    resp.raise_for_status()
    data = resp.json()

    try:
        return data["choices"][0]["message"]["content"]
    except (KeyError, IndexError):
        raise RuntimeError(f"Unexpected OpenRouter response structure: {data}")


# ==================== REACT AGENT ====================

ACTION_PATTERN = re.compile(r'Action:\s*([a-zA-Z_]+)\(\"(.*)\"\)')


class ReactMultiToolAgent:
    """
    Multi-tool ReAct agent with:

    - Tools: search_docs, calculator, now, unit_convert
    - Conversation memory
    - Safety: max steps, repeated tool call protection
    """

    def __init__(self, max_steps: int = 8):
        self.tools = build_tool_registry()
        self.max_steps = max_steps
        self.memory: List[str] = []  # simple list of "User: ..." / "Agent: ..." entries

    # ---------- Prompt Construction ----------

    def _build_tool_section(self) -> str:
        lines = ["Available tools:"]
        for tool in self.tools.values():
            lines.append(f"- {tool.name}: {tool.description}")
            lines.append(f"  Usage example: {tool.usage}")
        return "\n".join(lines)

    def _build_memory_section(self) -> str:
        if not self.memory:
            return "No previous conversation.\n"
        return "Conversation memory:\n" + "\n".join(self.memory) + "\n"

    def build_initial_prompt(self, user_question: str) -> str:
        """
        Build the initial ReAct prompt, including:
        - Explanation of the role
        - Tool descriptions
        - Format / rules
        - Conversation memory
        - Current user question
        """
        tool_section = self._build_tool_section()
        memory_section = self._build_memory_section()

        return f"""
You are a ReAct-style assistant that can think step-by-step and use tools.

Your job:
- Use the tools when needed.
- Use your conversation memory when helpful.
- Avoid hallucinations.
- Always follow the specified format.

{tool_section}

ReAct format (you MUST follow this exactly):

Thought: describe what you are thinking or planning
Action: tool_name("argument string")
Observation: result of the tool call
Thought: ...
...
Final Answer: the final answer to the user (no tools here)

You must NOT use any special tool-calling syntax like:
<|start|>assistant, <|channel|>, or JSON tool calls.

Only use the exact format:
Thought:
Action: tool_name("argument")
Observation:
Final Answer:


Rules:
- Only use tools listed above. Do NOT invent new tools.
- Use at most one Action per turn.
- Do NOT put tool calls inside Thought.
- Arguments must always be inside double quotes.
- Do not call the same tool with the same arguments more than once.
- If you already know the answer (from memory or previous Observations),
  you may skip tools and go directly to Final Answer.
- When you are done, you MUST produce exactly one line starting with:
  Final Answer:

{memory_section}
User question: {user_question}

Begin your reasoning now.
"""

    # ---------- Parsing & Safety ----------

    @staticmethod
    def parse_action(model_output: str) -> Optional[Tuple[str, str]]:
        """
        Extract 'Action: tool_name("arg")' from the model output.
        Returns (tool_name, arg) or None if not found.
        """
        # Find the last Action line if multiple are present
        matches = ACTION_PATTERN.findall(model_output)
        if not matches:
            return None
        tool_name, arg = matches[-1]
        return tool_name.strip(), arg.strip()

    # ---------- Main Run Loop ----------

    def run(self, question: str) -> str:
        """
        Run a full ReAct loop for a single user question.
        Returns the final answer string.
        """
        prompt = self.build_initial_prompt(question)
        scratchpad = prompt

        used_actions = set()  # track (tool_name, arg) pairs

        for step in range(1, self.max_steps + 1):
            print(f"\n===== LLM STEP {step} =====")
            model_output = call_openrouter(scratchpad)
            print(model_output)

            # Check for Final Answer
            if "Final Answer:" in model_output:
                final = model_output.split("Final Answer:", 1)[1].strip()
                self._update_memory(question, final)
                return final

            # Try to parse an action
            action = self.parse_action(model_output)
            if action is None:
                # Ask model again with an error hint
                scratchpad += (
                    f"\nThe previous response did not contain a valid Action line. "
                    f"Remember to use 'Action: tool_name(\"argument\")' or provide "
                    f"'Final Answer:' if you are done.\n"
                )
                continue

            tool_name, arg = action
            key = (tool_name, arg)

            # Repeated tool call protection
            if key in used_actions:
                observation = (
                    f"Error: repeated tool call detected for {tool_name}({arg!r}). "
                    "Do not repeat the same tool with the same argument. Use this information "
                    "and move toward a Final Answer."
                )
            else:
                used_actions.add(key)
                observation = self._execute_tool(tool_name, arg)

            # Append model output + Observation to scratchpad
            scratchpad += model_output + f"\nObservation: {observation}\n"

        # If we get here, max steps were reached
        fail_msg = "Error: maximum reasoning steps reached without a Final Answer."
        self._update_memory(question, fail_msg)
        return fail_msg

    # ---------- Tool Execution & Memory ----------

    def _execute_tool(self, tool_name: str, arg: str) -> str:
        tool = self.tools.get(tool_name)
        if tool is None:
            return (
                f"Error: unknown tool '{tool_name}'. "
                f"Use only the available tools listed in the prompt."
            )

        try:
            return tool.func(arg)
        except Exception as e:
            return f"Error while executing tool {tool_name}: {e}"

    def _update_memory(self, question: str, answer: str) -> None:
        """
        Store the interaction in a simple memory buffer.
        """
        self.memory.append(f"User: {question}")
        self.memory.append(f"Agent: {answer}")


# ==================== CLI / ENTRYPOINT ====================

def main():
    if OPENROUTER_API_KEY == "YOUR_OPENROUTER_API_KEY_HERE":
        print("ERROR: Please set OPENROUTER_API_KEY at the top of the file before running.")
        sys.exit(1)

    agent = ReactMultiToolAgent(max_steps=8)

    if len(sys.argv) > 1:
        # One-shot mode: question passed as command-line argument
        question = " ".join(sys.argv[1:])
        answer = agent.run(question)
        print("\n=== FINAL ANSWER ===")
        print(answer)
        return

    # Interactive mode
    print("Multi-Tool ReAct Agent (OpenRouter + Mistral)")
    print("Type 'exit' or 'quit' to leave.\n")

    while True:
        try:
            question = input("You: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nExiting.")
            break

        if question.lower() in ("exit", "quit"):
            print("Goodbye!")
            break

        if not question:
            continue

        answer = agent.run(question)
        print(f"\nAgent: {answer}\n")


if __name__ == "__main__":
    main()
