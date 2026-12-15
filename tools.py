"""Tool descriptions + the invoker that runs them.

Every tool is described by four things:
  1. what       - what the tool is about
  2. when       - when the model should call it
  3. input      - the input contract (JSON schema; validated by a dataclass)
  4. output     - the output contract (JSON schema; validated by a dataclass)

`ToolRegistry.specs()` renders those into the OpenAI/OpenRouter `tools` format
(what + when are merged into the model-facing description).
`ToolRegistry.invoke()` validates input, runs the handler, validates output and
never raises: failures come back as {"error": ...} so the model can correct itself.
`run_with_tools()` is the loop: model -> tool calls -> invoker -> model -> ...
"""

from __future__ import annotations

import json
import re
import sys
from dataclasses import dataclass
from typing import Any, Callable

import llm
from schemas import AnalysisRequest, AnalysisResult, SchemaError


# ------------------------------------------------------------ tool model ---

@dataclass
class Tool:
    name: str
    what: str                      # 1. what the tool is about
    when: str                      # 2. when it should be invoked
    input_schema: dict             # 3. input contract (JSON schema)
    output_schema: dict            # 4. output contract (JSON schema)
    parse_input: Callable[[dict], Any]       # dict -> validated input dataclass
    handler: Callable[[Any], Any]            # input dataclass -> output dataclass
    validate_output: Callable[[Any, Any], None] = lambda inp, out: None

    def description(self) -> str:
        return f"{self.what}\n\nUse this tool when: {self.when}"

    def spec(self) -> dict:
        return {
            "type": "function",
            "function": {
                "name": self.name,
                "description": self.description(),
                "parameters": self.input_schema,
            },
        }


class ToolRegistry:
    def __init__(self) -> None:
        self._tools: dict[str, Tool] = {}

    def register(self, tool: Tool) -> Tool:
        if tool.name in self._tools:
            raise ValueError(f"tool '{tool.name}' already registered")
        self._tools[tool.name] = tool
        return tool

    def specs(self) -> list[dict]:
        return [t.spec() for t in self._tools.values()]

    def describe(self) -> str:
        """Human-readable summary of every tool (the four questions)."""
        out = []
        for t in self._tools.values():
            out.append(
                f"TOOL: {t.name}\n"
                f"  1. What:   {t.what}\n"
                f"  2. When:   {t.when}\n"
                f"  3. Input:  {json.dumps(t.input_schema)}\n"
                f"  4. Output: {json.dumps(t.output_schema)}"
            )
        return "\n\n".join(out)

    def invoke(self, name: str, arguments: str | dict) -> dict:
        """Run a tool. Always returns a dict: the output contract, or {"error": ...}."""
        tool = self._tools.get(name)
        if tool is None:
            return {"error": f"unknown tool '{name}'", "available": list(self._tools)}
        try:
            args = json.loads(arguments) if isinstance(arguments, str) else arguments
            inp = tool.parse_input(args)
        except (json.JSONDecodeError, SchemaError) as e:
            return {"error": f"invalid input for '{name}': {e}"}
        try:
            out = tool.handler(inp)
            tool.validate_output(inp, out)
        except SchemaError as e:
            return {"error": f"tool '{name}' produced invalid output: {e}"}
        except llm.LLMError as e:
            return {"error": f"tool '{name}' failed: {type(e).__name__}: {e}"}
        return out.to_dict()


# ------------------------------------------------------------ the loop -----

def run_with_tools(
    prompt: str,
    registry: ToolRegistry,
    *,
    system: str | None = None,
    max_steps: int = 5,
    chat_fn: Callable[..., llm.LLMResponse] = llm.chat,
    **chat_kwargs: Any,
) -> str:
    """Let the model call tools until it produces a final answer."""
    messages: list[dict] = [{"role": "user", "content": prompt}]
    for step in range(max_steps):
        resp = chat_fn(messages, system=system, tools=registry.specs(), **chat_kwargs)
        if not resp.tool_calls:
            return resp.content
        messages.append(resp.message)
        for call in resp.tool_calls:
            fn = call["function"]
            print(f"[tools] step {step + 1}: model called {fn['name']}", file=sys.stderr)
            result = registry.invoke(fn["name"], fn.get("arguments") or "{}")
            messages.append(
                {"role": "tool", "tool_call_id": call["id"], "content": json.dumps(result)}
            )
    raise llm.LLMError(f"no final answer after {max_steps} tool-calling steps")


# ----------------------------------------------- tool: detect_vulnerabilities

_LINES = {"type": "array", "items": {"type": "integer", "minimum": 1}, "minItems": 1}

DETECT_INPUT_SCHEMA = {
    "type": "object",
    "properties": {
        "file": {"type": "string", "description": "Path of the source file."},
        "functions": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "name": {"type": "string"},
                    "start_line": {"type": "integer", "minimum": 1},
                    "end_line": {"type": "integer", "minimum": 1},
                    "code": {"type": "string", "description": "Full source of the function."},
                },
                "required": ["name", "start_line", "end_line", "code"],
            },
        },
    },
    "required": ["file", "functions"],
}

DETECT_OUTPUT_SCHEMA = {
    "type": "object",
    "properties": {
        "findings": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "function": {"type": "string"},
                    "vulnerabilities": {
                        "type": "array",
                        "items": {
                            "type": "object",
                            "properties": {
                                "type": {"type": "string", "description": "e.g. sql_injection, xss, command_injection"},
                                "line_numbers": _LINES,
                            },
                            "required": ["type", "line_numbers"],
                        },
                    },
                },
                "required": ["function", "vulnerabilities"],
            },
        }
    },
    "required": ["findings"],
}

DETECT_SYSTEM = (
    "You are a security code auditor. You receive JSON describing functions with absolute "
    "file line numbers. Reply with ONLY JSON matching this schema, no prose, no code fences:\n"
    + json.dumps(DETECT_OUTPUT_SCHEMA)
    + "\nRules: include every input function (empty vulnerabilities list if clean); "
    "line_numbers must be absolute and within that function's start_line..end_line; "
    "use these types where they fit: sql_injection, command_injection, xss, path_traversal, "
    "ssrf, insecure_deserialization, hardcoded_secret, weak_crypto, broken_auth, "
    "buffer_overflow, race_condition, other."
)


def _extract_json(text: str) -> str:
    m = re.search(r"```(?:json)?\s*(.*?)```", text, re.S)
    return (m.group(1) if m else text).strip()


def detect_vulnerabilities(req: AnalysisRequest, *, retries: int = 1) -> AnalysisResult:
    """Ask the LLM to audit the functions; re-ask once if the reply breaks the contract."""
    messages = [{"role": "user", "content": req.to_json()}]
    last_err: SchemaError | None = None
    for _ in range(retries + 1):
        resp = llm.chat(messages, system=DETECT_SYSTEM, temperature=0)
        try:
            result = AnalysisResult.from_json(_extract_json(resp.content))
            result.validate_against(req)
            return result
        except SchemaError as e:
            last_err = e
            messages += [
                {"role": "assistant", "content": resp.content},
                {"role": "user", "content": f"Your reply broke the contract: {e}. Reply again with only valid JSON."},
            ]
    raise SchemaError(f"model never returned a valid result: {last_err}")


DETECT_TOOL = Tool(
    name="detect_vulnerabilities",
    what=(
        "Security audit of source-code functions. Takes functions with their absolute file "
        "line ranges and source, and returns, per function, each kind of security "
        "vulnerability found with the exact line numbers where it occurs."
    ),
    when=(
        "the user asks whether code is safe/vulnerable, wants a security review, or shares "
        "functions to check for injection, XSS, path traversal, hardcoded secrets, weak "
        "crypto, etc. Do NOT use it for style, performance or non-security bugs."
    ),
    input_schema=DETECT_INPUT_SCHEMA,
    output_schema=DETECT_OUTPUT_SCHEMA,
    parse_input=AnalysisRequest.from_dict,
    handler=detect_vulnerabilities,
    validate_output=lambda inp, out: out.validate_against(inp),
)

registry = ToolRegistry()
registry.register(DETECT_TOOL)


if __name__ == "__main__":
    print(registry.describe())
