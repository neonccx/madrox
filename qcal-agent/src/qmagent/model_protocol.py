"""Translate provider envelopes; calibration decisions remain provider independent."""

from __future__ import annotations

import json

from .contracts import TOOLS
from .conversation import validate_proposal
from .training_contract import parse_decision_message


def operation_tools() -> list[dict]:
    return [{"type": "function", "function": {
        "name": "propose_operation", "description": "Propose a local controller operation, subject to operator confirmation.",
        "parameters": {"type": "object", "properties": {
            "command": {"type": "string", "enum": ["plan", "step", "run", "status", "report", "goal", "diagnostic"]},
            "limit": {"type": "integer", "minimum": 1, "maximum": 1000},
            "target": {"type": "string", "enum": list(TOOLS)},
            "report": {"type": "boolean"},
        }, "required": ["command"], "additionalProperties": False},
        "strict": False,
    }}]


def chat_reply(message: dict) -> str:
    """Map a standard tool proposal into the terminal's existing confirmation UI."""
    content = message.get("content") or ""
    if not isinstance(content, str):
        raise ValueError("Chat content must be text")
    if message.get("tool_calls"):
        proposal = validate_proposal(parse_decision_message(message, "propose_operation"))
        # This tag is an internal UI representation, never the wire protocol.
        content += "\n<qm_action>" + json.dumps(proposal, ensure_ascii=False) + "</qm_action>"
    elif "<qm_action>" in content:
        raise ValueError("Operation requests must use propose_operation tool calls")
    if not content.strip():
        raise ValueError("Model API returned neither text nor an operation proposal")
    return content


def anthropic_request(payload: dict) -> dict:
    """Convert the common OpenAI message/tool shape to native Messages API."""
    systems, messages = [], []
    for message in payload["messages"]:
        role = message["role"]
        if role in {"system", "developer"}:
            systems.append(message["content"])
            continue
        if role == "tool":
            converted = {"role": "user", "content": [{
                "type": "tool_result", "tool_use_id": message["tool_call_id"],
                "content": message["content"],
            }]}
        else:
            blocks = []
            if message.get("content"):
                blocks.append({"type": "text", "text": message["content"]})
            for call in message.get("tool_calls", []):
                function = call["function"]
                blocks.append({"type": "tool_use", "id": call["id"],
                               "name": function["name"], "input": json.loads(function["arguments"])})
            converted = {"role": role, "content": blocks}
        # Anthropic groups consecutive tool results into one user turn.
        if messages and messages[-1]["role"] == converted["role"]:
            messages[-1]["content"].extend(converted["content"])
        else:
            messages.append(converted)
    result = {"model": payload["model"], "messages": messages,
              "max_tokens": payload.get("max_completion_tokens", payload.get("max_tokens"))}
    if systems:
        result["system"] = "\n\n".join(systems)
    if payload.get("tools"):
        result["tools"] = [{"name": tool["function"]["name"],
                            "description": tool["function"]["description"],
                            "input_schema": tool["function"]["parameters"]}
                           for tool in payload["tools"]]
        # Some reasoning models reject forced tool choice. Require the call in
        # the prompt and validate its presence locally instead.
        result["tool_choice"] = {"type": "auto", "disable_parallel_tool_use": True}
    return result


def anthropic_response(body: dict) -> dict:
    """Convert text and client tool-use blocks to the common response envelope."""
    blocks = body.get("content")
    if not isinstance(blocks, list):
        raise ValueError("Anthropic response must contain content blocks")
    text, calls = [], []
    for block in blocks:
        if not isinstance(block, dict):
            raise ValueError("Invalid Anthropic content block")
        if block.get("type") == "text":
            text.append(block["text"])
        elif block.get("type") == "tool_use":
            calls.append({"id": block["id"], "type": "function", "function": {
                "name": block["name"],
                "arguments": json.dumps(block["input"], ensure_ascii=False, allow_nan=False),
            }})
    message = {"role": "assistant", "content": "".join(text) or None}
    if calls:
        message["tool_calls"] = calls
    usage = body.get("usage") or {}
    reason = {"tool_use": "tool_calls", "max_tokens": "length", "end_turn": "stop"}.get(body.get("stop_reason"), body.get("stop_reason"))
    return {"choices": [{"message": message, "finish_reason": reason}],
            "usage": {"prompt_tokens": usage.get("input_tokens"),
                      "completion_tokens": usage.get("output_tokens")}}
