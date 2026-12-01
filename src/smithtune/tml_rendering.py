"""Tinker rendering and completion parsing with Thinking Machines' tml-renderers.

Each model uses the renderer Tinker recommends for it. Smithtune still chooses
which tokens receive loss: every assistant target is rendered once against its
own completion prompt, and only that target's tokens are weighted.
"""

from __future__ import annotations

import json
from importlib import metadata
from typing import Any

from smithtune.hf_rendering import TokenDatum
from smithtune.providers.base import ModelSpec, PipelineError


TML_RENDERING_VERSION = "smithtune-tml-v1"
PARSING_VERSION = "smithtune-tml-replay-v1"
# Renderer alias -> (tokenizer model, thinking-history mode). Qwen3.8 keeps
# historical reasoning; the others strip it from earlier turns.
TML_MODELS = {
    "tml_qwen3_8": ("Qwen/Qwen3.8-27B", "preserved"),
    "tml_qwen3_5": ("Qwen/Qwen3.5-9B", "interleaved"),
    "tml_nemotron3": ("nvidia/NVIDIA-Nemotron-3-Super-120B-A12B-BF16", "interleaved"),
    "tml_nemotron3_ultra": ("nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16", "interleaved"),
}
_MESSAGE_KEYS = ("role", "content", "reasoning_content", "tool_calls", "tool_call_id", "name")


def _factories(renderer: str) -> tuple[Any, Any | None]:
    """Thinking-on and, for models with a thinking switch, thinking-off renderers."""
    try:
        from tml_renderers import renderers
    except ImportError as exc:
        raise PipelineError(
            "tml-renderers is unavailable; reinstall using the installation command in the README, "
            "then run smithtune doctor"
        ) from exc
    return {
        # Qwen3.8's default effort matches its official template's default (xhigh).
        "tml_qwen3_8": (renderers.Qwen38, None),
        "tml_qwen3_5": (renderers.Qwen35, None),
        "tml_nemotron3": (renderers.Nemotron3, renderers.Nemotron3.disable_thinking),
        # Nemotron 3.5 Lightning shares the Nemotron-3 Ultra format.
        "tml_nemotron3_ultra": (renderers.Nemotron3.ultra, renderers.Nemotron3.ultra_disable_thinking),
    }[renderer]


def tml_rendering_version() -> str:
    try:
        return f"{TML_RENDERING_VERSION};tml-renderers=={metadata.version('tml-renderers')}"
    except metadata.PackageNotFoundError as exc:
        raise PipelineError("tml-renderers is missing; run smithtune doctor") from exc


def validate_tml_model(model: ModelSpec) -> None:
    expected = TML_MODELS.get(model.renderer)
    if expected is None or expected[0] != model.tokenizer_model:
        raise PipelineError(
            f"Tinker renderer {model.renderer} is not a supported tml-renderers configuration; prepare again"
        )
    if model.thinking_trace_history_mode not in {"", expected[1]}:
        raise PipelineError("tml renderer conflicts with thinking_trace_history_mode")


def has_reasoning(message: dict[str, Any]) -> bool:
    reasoning = message.get("reasoning_content")
    return isinstance(reasoning, str) and bool(reasoning.strip())


def turn_has_reasoning(messages: list[dict[str, Any]]) -> bool:
    """Whether any assistant message since the last user message carries reasoning.

    A thinking switch applies to a whole agent turn: with thinking on, an
    assistant message without reasoning renders an empty reasoning block.
    """
    start = max((index for index, message in enumerate(messages) if message.get("role") == "user"), default=-1)
    return any(message.get("role") == "assistant" and has_reasoning(message) for message in messages[start + 1:])


def _openai_messages(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Canonical OpenAI chat dicts; tool-call arguments stay the recorded JSON text."""
    result = []
    for message in messages:
        item = {key: message[key] for key in _MESSAGE_KEYS if message.get(key) is not None}
        item.setdefault("content", "")
        calls = []
        for call in message.get("tool_calls") or []:
            function = dict(call.get("function") or {})
            arguments = function.get("arguments", "{}")
            try:
                parsed = json.loads(arguments) if isinstance(arguments, str) else arguments
            except ValueError as exc:
                raise PipelineError("tool-call arguments must be a JSON object") from exc
            if not isinstance(parsed, dict):
                raise PipelineError("tool-call arguments must be a JSON object")
            if not isinstance(arguments, str):
                function["arguments"] = json.dumps(arguments, ensure_ascii=False)
            calls.append({"id": call.get("id"), "type": "function", "function": function})
        if calls:
            item["tool_calls"] = calls
        result.append(item)
    return result


def _token_ids(spans: Any) -> list[int]:
    from tml_renderers import chat

    tokens: list[int] = []
    for span in spans:
        inner = span.span
        if not isinstance(inner, chat.EncodedTextTokenSpan):
            raise PipelineError("tml-renderers produced non-text tokens; Tinker training supports text only")
        tokens.extend(inner.tokens)
    return tokens


class TMLRenderer:
    """Train each assistant against the completion prompt Tinker samples from."""

    def __init__(self, model: ModelSpec) -> None:
        validate_tml_model(model)
        self.model = model
        thinking_on, thinking_off = _factories(model.renderer)
        self._renderers = {True: thinking_on(), False: thinking_off() if thinking_off else None}
        self.tokenizer = self._renderers[True].tokenizer
        # Replay prompt mode for models with a thinking switch; set from the
        # prepared reasoning policy so replay matches how targets were trained.
        self.replay_thinking = True

    @property
    def thinking_switch(self) -> bool:
        return self._renderers[False] is not None

    def _renderer(self, thinking: bool) -> Any:
        return self._renderers[thinking if self.thinking_switch else True]

    def _chat(self, messages: list[dict[str, Any]], tools: Any) -> Any:
        from tml_renderers import chat

        try:
            return chat.OpenAIMessage.from_openai_chat_dicts(_openai_messages(messages), tools=list(tools or []) or None)
        except PipelineError:
            raise
        except Exception as exc:
            raise PipelineError(f"tml-renderers rejected this trajectory: {exc}") from exc

    def completion(self, messages: list[dict[str, Any]], tools: Any = None, *, thinking: bool | None = None):
        """Return the sampling prompt tokens and the parser for its completion."""
        if thinking is None:
            thinking = self.replay_thinking
        try:
            spans, parser = self._renderer(thinking).render_for_completion(self._chat(messages, tools))
        except PipelineError:
            raise
        except Exception as exc:
            raise PipelineError(f"tml-renderers could not render this prompt: {exc}") from exc
        return _token_ids(spans), parser

    def prompt_tokens(self, messages: list[dict[str, Any]], tools: Any = None) -> list[int]:
        return self.completion(messages, tools)[0]

    def stop(self) -> list[int]:
        stop = self._renderers[True].stop()
        if not isinstance(stop, list) or not stop or not all(type(token) is int for token in stop):
            raise PipelineError("tml renderer has no stop tokens")
        return stop

    def render(self, messages: list[dict[str, Any]], tools: Any = None, *, final_target: bool = True) -> list[TokenDatum]:
        """Render the final assistant message as the only target of its own datum."""
        if not final_target:
            raise PipelineError("tml rendering trains one final assistant target per datum")
        if not messages or messages[-1].get("role") != "assistant":
            raise PipelineError("the trajectory contains no assistant training targets")
        thinking = turn_has_reasoning(messages) if self.thinking_switch else True
        prompt, _ = self.completion(messages[:-1], tools, thinking=thinking)
        try:
            # A later turn can strip earlier reasoning, so the renderer may split
            # history into several examples; the last one ends with this target.
            example = self._renderer(thinking).render_for_sft(self._chat(messages, tools))[-1]
        except PipelineError:
            raise
        except Exception as exc:
            raise PipelineError(f"tml-renderers could not render this target: {exc}") from exc
        tokens = _token_ids(example.input_token_spans)
        if tokens[:len(prompt)] != prompt:
            raise PipelineError("tml assistant target does not extend its completion prompt")
        weights = [float(weight) for weight in example.per_token_loss_weight_unshifted]
        if len(weights) != len(tokens):
            raise PipelineError("tml renderer returned mismatched loss weights")
        end = len(tokens)
        while end > len(prompt) and weights[end - 1] <= 0:
            end -= 1
        if end <= len(prompt) or any(weight <= 0 for weight in weights[len(prompt):end]):
            raise PipelineError("tml assistant target is not one contiguous weighted span after its prompt")
        # Only this target trains; the renderer's weights on earlier assistant
        # messages are replaced by zero loss.
        return [TokenDatum(tokens[:end], [0.0] * len(prompt) + [1.0] * (end - len(prompt)))]


def configure_replay_reasoning(renderer: Any, reasoning_policy: str) -> Any:
    """Prompt replay in the thinking mode the prepared targets were trained with."""
    if isinstance(renderer, TMLRenderer) and renderer.thinking_switch:
        renderer.replay_thinking = reasoning_policy == "preserve"
    return renderer


def _call(call: dict[str, Any]) -> dict[str, Any]:
    """Keep the parser's tool call, including its ID; require JSON-object arguments."""
    function = call.get("function") or {}
    name, arguments = function.get("name"), function.get("arguments", "{}")
    if not isinstance(name, str) or not name:
        raise ValueError("invalid tool name")
    if not isinstance(arguments, str) or not isinstance(json.loads(arguments), dict):
        raise ValueError("tool-call arguments must be a JSON object")
    return {"id": call.get("id"), "type": "function", "function": {"name": name, "arguments": arguments}}


def parse_completion(renderer: TMLRenderer, parser: Any, tokens: list[int], stop_reason: str) -> dict[str, Any]:
    """Return evaluator-compatible assistant output, retaining malformed raw text.

    The renderer's parser separates reasoning, content, and tool calls. Output
    that is length-limited, fails to parse, or never closes a thinking-mode
    reasoning channel is invalid.
    """
    from tml_renderers import chat

    raw = renderer.tokenizer.decode(tokens)
    candidate: dict[str, Any] = {"role": "assistant", "content": raw}
    sampling = {"format_valid": False, "raw_text": raw, "stop_reason": stop_reason}
    candidate["sampling"] = sampling
    stops = renderer.stop()
    parse_tokens = list(tokens)
    if stop_reason == "stop" and (not parse_tokens or parse_tokens[-1] not in stops):
        # Tinker may omit the matched stop token; the parser needs it to close the message.
        parse_tokens.append(stops[0])
    try:
        result = parser.parse_tokens(parse_tokens)
        messages = chat.OpenAIMessage.to_openai_chat_dicts(chat.OpenAIMessage.from_messages(result.messages))
        if len(messages) != 1 or messages[0].get("role") != "assistant":
            raise ValueError("completion did not parse to one assistant message")
        message = messages[0]
        content = message.get("content") or ""
        if isinstance(content, list):
            # Text around tool calls arrives as separate text parts.
            if not all(isinstance(part, dict) and part.get("type") == "text" for part in content):
                raise ValueError("completion content is not text")
            content = "".join(part.get("text") or "" for part in content)
        if not isinstance(content, str):
            raise ValueError("completion content is not text")
        calls = [_call(call) for call in message.get("tool_calls") or []]
        if message.get("content") is None and not calls:
            raise ValueError("unclosed reasoning channel")
        candidate.update(content=content.strip(), reasoning_content=(message.get("reasoning_content") or "").strip())
        if calls:
            candidate["tool_calls"] = calls
        sampling["format_valid"] = stop_reason == "stop"
    except ValueError as exc:
        sampling["parse_error"] = str(exc).split("\n", 1)[0]
    return candidate
