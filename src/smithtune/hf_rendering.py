"""Model-native Hugging Face rendering for Baseten's token-level Loops API."""

from __future__ import annotations

import copy
import hashlib
import json
from dataclasses import dataclass
from typing import Any

from smithtune.providers.base import ModelSpec, PipelineError


HF_RENDERER = "hf_assistant"
INSTRUCT_RENDERERS = frozenset({"hf_llama32", "hf_ministral3"})
HF_RENDERING_VERSION = "smithtune-hf-trl-v2"


def template_sha256(template: str) -> str:
    return hashlib.sha256(template.encode("utf-8")).hexdigest()


@dataclass(frozen=True)
class TokenDatum:
    """Unshifted token IDs and binary loss weights, independent of a provider SDK."""

    token_ids: list[int]
    token_weights: list[float]


def load_tokenizer(model: ModelSpec) -> Any:
    """Load only tokenizer assets; never provision a trainer to obtain them."""
    try:
        from transformers import AutoTokenizer, PreTrainedConfig
    except ImportError as exc:
        raise PipelineError("Transformers is required for Baseten rendering; run smithtune doctor") from exc
    try:
        # An explicit generic config avoids model-only RoPE validation for models
        # newer than Transformers. Tokenizer selection still uses tokenizer_config.
        return AutoTokenizer.from_pretrained(
            model.tokenizer_model,
            revision=model.tokenizer_revision,
            trust_remote_code=model.trust_remote_code,
            # Ministral needs its model config to select the correct BPE backend.
            # A generic config selects LlamaTokenizer and drops spaces.
            config=None if model.renderer == "hf_ministral3" else PreTrainedConfig(),
        )
    except Exception as exc:
        raise PipelineError(
            f"could not load tokenizer {model.tokenizer_model} at {model.tokenizer_revision}; "
            "check Hub connectivity and the local cache"
        ) from exc


def validate_hf_model(model: ModelSpec) -> None:
    if model.renderer != HF_RENDERER and not (
        model.provider == "sagemaker" and model.renderer in INSTRUCT_RENDERERS | {"hf_lfm2"}
    ):
        raise PipelineError(
            f"Baseten renderer {model.renderer} is not supported by the native HF path; "
            "prepare again with a supported Baseten model"
        )
    if model.thinking_trace_history_mode not in {"", "preserved"}:
        raise PipelineError(
            f"renderer {model.renderer} conflicts with thinking_trace_history_mode="
            f"{model.thinking_trace_history_mode}; use preserved"
        )


class HFRenderer:
    """Use native generation spans, optionally restricted to the final target."""

    def __init__(self, model: ModelSpec, tokenizer: Any) -> None:
        validate_hf_model(model)
        self.tokenizer = tokenizer
        self.lfm = model.renderer == "hf_lfm2"
        try:
            self.template = tokenizer.get_chat_template()
        except (AttributeError, ValueError) as exc:
            raise PipelineError("the selected tokenizer has no usable chat template") from exc
        if not isinstance(self.template, str) or not self.template:
            raise PipelineError("the selected tokenizer has no usable chat template")
        if model.template_sha256 and template_sha256(self.template) != model.template_sha256:
            raise PipelineError("tokenizer chat template differs from the prepared manifest; prepare again")
        try:
            from trl.chat_template_utils import get_training_chat_template
        except ImportError as exc:
            raise PipelineError("TRL is required for Baseten rendering; run smithtune doctor") from exc
        try:
            self.mask_template = get_training_chat_template(tokenizer) or self.template
        except ValueError as exc:
            raise PipelineError(
                "the selected chat template has no supported assistant-mask template; "
                "prepare with a supported model and tokenizer revision"
            ) from exc

    def render(self, messages: list[dict[str, Any]], tools: Any = None, *, final_target=False) -> list[TokenDatum]:
        normalized = _normalize_messages(messages)
        kwargs = {
            "tools": tools,
            "add_generation_prompt": False,
            "preserve_thinking": True,
        }
        try:
            original = self.tokenizer.apply_chat_template(
                normalized, chat_template=self.template, tokenize=False, **kwargs,
            )
            annotated = self.tokenizer.apply_chat_template(
                normalized, chat_template=self.mask_template, tokenize=False, **kwargs,
            )
            if original != annotated:
                raise PipelineError("assistant-mask annotations changed the native chat template output")
            encoded = self.tokenizer.apply_chat_template(
                normalized, chat_template=self.mask_template,
                tokenize=True, return_dict=True, return_assistant_tokens_mask=True,
                **kwargs,
            )
        except PipelineError:
            raise
        except Exception as exc:
            raise PipelineError("the selected tokenizer could not render this trajectory with assistant masks") from exc
        tokens = encoded.get("input_ids")
        masks = encoded.get("assistant_masks")
        if (
            not isinstance(tokens, list) or not isinstance(masks, list)
            or len(tokens) != len(masks) or not tokens
            or any(isinstance(token, bool) or not isinstance(token, int) or token < 0 for token in tokens)
            or any(mask not in (0, 1) for mask in masks)
            or not any(masks)
        ):
            raise PipelineError("the tokenizer returned invalid or empty assistant loss masks")
        if final_target:
            if normalized[-1]["role"] != "assistant":
                raise PipelineError("final target must be an assistant")
            # Token boundary, not a character offset. Reject templates that
            # rewrite history when the response is appended.
            prefix = self.tokenizer.apply_chat_template(
                normalized[:-1], chat_template=self.template, tokenize=True,
                return_dict=False, **kwargs,
            )
            if tokens[:len(prefix)] != prefix:
                raise PipelineError("assistant target changes the native history prefix")
            masks = [0] * len(prefix) + masks[len(prefix):]
            if not any(masks):
                raise PipelineError("final assistant target has no loss tokens")
            if self.lfm:
                from smithtune.training.lfm import validate_target

                start = masks.index(1)
                if tokens[:start] != self.prompt_tokens(messages[:-1], tools):
                    raise PipelineError("LiquidAI assistant mask differs from its replay prompt")
                validate_target(self.tokenizer, tokens[start:], normalized[-1])
        return [TokenDatum(tokens, [float(mask) for mask in masks])]

    def prompt_tokens(self, messages: list[dict[str, Any]], tools: Any = None) -> list[int]:
        try:
            return self.tokenizer.apply_chat_template(
                _normalize_messages(messages), tools=tools, chat_template=self.template,
                tokenize=True, return_dict=False, add_generation_prompt=True, preserve_thinking=True,
            )
        except Exception as exc:
            raise PipelineError("the selected tokenizer could not render the replay prompt") from exc


def _normalize_messages(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    normalized = copy.deepcopy(messages)
    for message in normalized:
        # Canonical OpenAI tool-call arguments are JSON strings; HF templates
        # iterate the parsed argument object when formatting function parameters.
        for call in message.get("tool_calls") or []:
            function = call.get("function", {})
            arguments = function.get("arguments", {})
            if isinstance(arguments, str):
                try:
                    arguments = json.loads(arguments)
                except ValueError as exc:
                    raise PipelineError("tool-call arguments must be a JSON object") from exc
            if not isinstance(arguments, dict):
                raise PipelineError("tool-call arguments must be a JSON object")
            function["arguments"] = arguments
    return normalized
