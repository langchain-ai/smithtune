"""Reproducible native prompts and final assistant loss for Llama 3.2 and Ministral 3."""
from __future__ import annotations

from datetime import UTC, date, datetime
import json
from typing import Any

from smithtune.hf_rendering import TokenDatum, _normalize_messages, template_sha256
from smithtune.providers.base import ModelSpec, PipelineError
from smithtune.providers.baseten.sampling_formats import parse_completion


def template_date(model: ModelSpec) -> date:
    """Both templates consult the clock. Reuse the preparation date even on another host."""
    if not model.rendering_version:
        return datetime.now(UTC).date()
    try:
        return date.fromisoformat(model.rendering_version.partition(";date=")[2].split(";")[0])
    except ValueError as exc:
        raise PipelineError("invalid prepared template date; prepare again") from exc


def _text_messages(messages):
    # LangSmith may store text as ordered blocks. Llama would stringify the
    # list and Ministral would insert separators or stringify tool results.
    normalized = _normalize_messages(messages)
    for message in normalized:
        content = message.get("content")
        if isinstance(content, list):
            if not all(isinstance(part, dict) and part.get("type") == "text"
                       and isinstance(part.get("text"), str) for part in content):
                raise PipelineError("only text content blocks are supported")
            message["content"] = "".join(part["text"] for part in content)
        elif content is not None and not isinstance(content, str):
            raise PipelineError("expected text message content")
    return normalized


class InstructRenderer:
    def __init__(self, model: ModelSpec, tokenizer: Any):
        self.model = model
        self.tokenizer = tokenizer
        self.today = template_date(model)
        # Llama's abbreviated month must be independent of the host locale.
        months = ("Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec")
        self.date_string = f"{self.today.day:02} {months[self.today.month - 1]} {self.today.year}"
        if model.template_sha256 and template_sha256(tokenizer.get_chat_template()) != model.template_sha256:
            raise PipelineError("tokenizer chat template differs from the prepared manifest; prepare again")

    def _encode(self, messages, tools, *, prompt):
        if not messages:
            raise PipelineError("missing conversation history")
        if tools and not any(m["role"] == "user" for m in messages):
            raise PipelineError("tool declarations require a user message")
        if tools and self.model.renderer == "hf_llama32":
            first = 1 if messages[0]["role"] == "system" else 0
            if len(messages) <= first or messages[first]["role"] != "user":
                raise PipelineError("tool declarations require a first user message")
        if self.model.renderer == "hf_llama32":
            for message in messages:
                calls = message.get("tool_calls")
                if not calls:
                    message.pop("tool_calls", None)
                elif len(calls) != 1 or message.get("content"):
                    raise PipelineError("Llama 3.2 requires a single tool call without accompanying assistant text")
        try:
            return self.tokenizer.apply_chat_template(
                messages, tools=tools or None, add_generation_prompt=prompt,
                tokenize=True, return_dict=False, strftime_now=self.today.strftime,
                date_string=self.date_string,
            )
        except Exception as exc:
            raise PipelineError(f"{self.model.name} could not render this conversation") from exc

    def prompt_tokens(self, messages, tools=None):
        return self._encode(_text_messages(messages), tools, prompt=True)

    def render(self, messages, tools=None, *, final_target=False) -> list[TokenDatum]:
        if final_target:
            if not messages or messages[-1]["role"] != "assistant":
                raise PipelineError("final target must be an assistant")
            return [self._target(messages, tools)]
        return [self._target(messages[:i + 1], tools)
                for i, message in enumerate(messages) if message["role"] == "assistant"]

    def _target(self, messages, tools) -> TokenDatum:
        normalized = _text_messages(messages)
        prompt = self._encode(normalized[:-1], tools, prompt=True)
        tokens = self._encode(normalized, tools, prompt=False)
        completion = tokens[len(prompt):]
        if tokens[:len(prompt)] != prompt or not completion or completion[-1] != self.tokenizer.eos_token_id:
            raise PipelineError("assistant target changes the replay prefix or lacks a native stop")
        candidate = parse_completion(self, self.model, completion, "stop", tools=tools)
        target = normalized[-1]
        if (not candidate["sampling"]["format_valid"]
                or candidate["content"] != (target.get("content") or "").strip()
                or _functions(_normalize_messages([candidate])[0]) != _functions(target)):
            raise PipelineError(f"{self.model.name} assistant response does not round-trip through its native format")
        return TokenDatum(tokens, [0.0] * len(prompt) + [1.0] * len(completion))


def _functions(message):
    return [(call["function"]["name"], json.dumps(call["function"]["arguments"], sort_keys=True, allow_nan=False))
            for call in message.get("tool_calls") or []]
