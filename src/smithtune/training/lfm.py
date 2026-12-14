"""Parse LiquidAI's bracketed tool calls as data. No model output is executed."""
from __future__ import annotations

import ast
import json
import math

from smithtune.providers.base import PipelineError

_START = "<|tool_call_start|>"
_END = "<|tool_call_end|>"


def _literal(node):
    # The native template prints Python scalars and JSON inside lists/maps.
    if isinstance(node, ast.Constant) and type(node.value) in (str, int, float, bool, type(None)):
        if isinstance(node.value, float) and not math.isfinite(node.value):
            raise ValueError("non-finite argument")
        return node.value
    if isinstance(node, ast.Name) and node.id in {"true", "false", "null"}:
        return {"true": True, "false": False, "null": None}[node.id]
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub):
        value = _literal(node.operand)
        if type(value) in (int, float):
            return -value
    if isinstance(node, ast.List):
        return [_literal(item) for item in node.elts]
    if isinstance(node, ast.Dict):
        result = {}
        for key, value in zip(node.keys, node.values, strict=True):
            name = _literal(key)
            if not isinstance(name, str) or name in result:
                raise ValueError("invalid or duplicate object key")
            result[name] = _literal(value)
        return result
    raise ValueError("expected literal tool arguments")


def _parse_calls(body: str) -> list[dict]:
    try:
        items = ast.parse(body.strip(), mode="eval").body
        if not isinstance(items, ast.List) or not items.elts:
            raise ValueError("expected a nonempty list of tool calls")
        calls = []
        for index, item in enumerate(items.elts):
            if not isinstance(item, ast.Call) or not isinstance(item.func, ast.Name) or item.args:
                raise ValueError("expected named tools with keyword arguments")
            arguments = {}
            for kw in item.keywords:
                if not kw.arg or kw.arg in arguments:
                    raise ValueError("invalid or repeated argument")
                arguments[kw.arg] = _literal(kw.value)
            calls.append({"id": f"call_{index}", "type": "function", "function": {
                "name": item.func.id, "arguments": json.dumps(arguments, ensure_ascii=False, allow_nan=False),
            }})
        return calls
    except (SyntaxError, RecursionError, OverflowError) as exc:
        raise ValueError("malformed LiquidAI tool calls") from exc


def parse_response(text: str) -> tuple[str, str, list[dict]]:
    reasoning = ""
    if text.startswith("<think>"):
        reasoning, close, text = text[len("<think>"):].partition("</think>")
        if not close:
            raise ValueError("unclosed reasoning channel")
    if any(tag in text for tag in ("<think>", "</think>", "<|im_start|>", "<|im_end|>")):
        raise ValueError("unexpected response boundary")
    if _START not in text and _END not in text:
        return reasoning.strip(), text.strip(), []
    if text.count(_START) != 1 or text.count(_END) != 1 or not text.rstrip().endswith(_END):
        raise ValueError("invalid tool-call boundary")
    content, body = text.rstrip().removesuffix(_END).split(_START)
    return reasoning.strip(), content.strip(), _parse_calls(body)


def validate_target(tokenizer, ids: list[int], message: dict) -> None:
    """Reject targets whose native tool syntax wouldn't recover the recorded arguments."""
    try:
        stop = ids.index(tokenizer.eos_token_id)
        if tokenizer.decode(ids[stop + 1:], skip_special_tokens=False).strip():
            raise ValueError("premature stop token")
        text = tokenizer.decode(ids[:stop], skip_special_tokens=False)
        _, _, calls = parse_response(text)
        expected = [call["function"] for call in message.get("tool_calls") or []]
        if len(calls) != len(expected):
            raise ValueError("different number of tool calls")
        for call, wanted in zip(calls, expected, strict=True):
            actual = call["function"]
            if actual["name"] != wanted["name"] or json.dumps(
                json.loads(actual["arguments"]), sort_keys=True
            ) != json.dumps(wanted["arguments"], sort_keys=True):
                raise ValueError("tool call changed")
    except ValueError as exc:
        raise PipelineError("LiquidAI response does not round-trip through the native tool format") from exc
