"""Resolve provider rendering and validate training and replay contexts."""

from __future__ import annotations

import re
from dataclasses import dataclass, replace
from importlib import metadata
from typing import Any

from smithtune.providers.base import ModelSpec, PipelineError


SFT_TARGET_POLICY = "last_assistant_message"

# Providers whose training and replay rendering uses the native HF/TRL path
# rather than the Fireworks cookbook renderers.
HF_RENDERED_PROVIDERS = frozenset({"baseten", "sagemaker"})
# Tinker also returns token IDs and binary loss weights, via tml-renderers.
TOKEN_RENDERED_PROVIDERS = HF_RENDERED_PROVIDERS | {"tinker"}


DEFAULT_REPLAY_MAX_TOKENS = 4_096


def uses_hf_renderer(model: ModelSpec) -> bool:
    return model.provider in HF_RENDERED_PROVIDERS


def rendering_version(model: ModelSpec) -> str:
    """Identify the installed formatting implementation, not just its alias."""
    if model.provider == "tinker":
        from smithtune.tml_rendering import tml_rendering_version

        return tml_rendering_version()
    try:
        transformers_version = metadata.version("transformers")
        if uses_hf_renderer(model):
            from smithtune.hf_rendering import HF_RENDERING_VERSION, INSTRUCT_RENDERERS
            from smithtune.native_rendering import NATIVE_MODELS, NATIVE_RENDERING_VERSION

            if model.renderer in INSTRUCT_RENDERERS:
                from smithtune.training.instruct import template_date

                return f"smithtune-instruct-v1;date={template_date(model)};transformers={transformers_version}"
            implementation = (
                NATIVE_RENDERING_VERSION if model.renderer in NATIVE_MODELS
                else f"{HF_RENDERING_VERSION};trl={metadata.version('trl')}"
            )
        else:
            cookbook_version = metadata.version("fireworks-training-cookbook")
            implementation = f"smithtune-target-v2;fireworks-cookbook=={cookbook_version}"
            if model.reasoning_effort is not None:
                implementation += f";reasoning_effort={model.reasoning_effort}"
    except metadata.PackageNotFoundError as exc:
        raise PipelineError("training dependencies are missing; run smithtune doctor") from exc
    return f"{implementation};transformers={transformers_version}"


def load_training_renderer(model: ModelSpec) -> Any:
    renderer_name = resolved_renderer_name(model)
    if model.rendering_version and model.rendering_version != rendering_version(model):
        raise PipelineError("rendering implementation differs from preparation; restore dependencies or prepare again")
    if model.provider == "tinker":
        from smithtune.tml_rendering import TMLRenderer

        return TMLRenderer(model)
    if uses_hf_renderer(model):
        from smithtune.hf_rendering import HFRenderer, INSTRUCT_RENDERERS, load_tokenizer
        from smithtune.native_rendering import NATIVE_MODELS, NativePrefixRenderer

        if model.renderer in NATIVE_MODELS:
            return NativePrefixRenderer(model, load_tokenizer(model))
        if model.renderer in INSTRUCT_RENDERERS:
            from smithtune.training.instruct import InstructRenderer

            return InstructRenderer(model, load_tokenizer(model))
        return HFRenderer(model, load_tokenizer(model))
    try:
        from training.renderer import get_renderer
        from training.utils.tokenizers import load_tokenizer
    except ImportError as exc:
        raise PipelineError("Fireworks training dependencies are missing; run smithtune doctor") from exc
    tokenizer = load_tokenizer(
        model.tokenizer_model, model.tokenizer_revision,
        trust_remote_code=model.trust_remote_code,
    )
    if model.template_sha256 and _tokenizer_template_hash(tokenizer) != model.template_sha256:
        raise PipelineError("tokenizer chat template differs from the prepared manifest; prepare again")
    renderer = get_renderer(renderer_name, tokenizer)
    return configure_reasoning_effort(renderer, model.reasoning_effort)


def configure_reasoning_effort(renderer: Any, effort: str | None) -> Any:
    """Apply GLM's native effort preamble in preparation, training, and replay."""
    if effort is None:
        return renderer
    from training.renderer.glm5 import GLM53FlashRenderer

    if not isinstance(effort, str) or effort not in {"low", "high", "max"}:
        raise PipelineError("reasoning_effort must be low, high, or max")
    if not isinstance(renderer, GLM53FlashRenderer):
        raise PipelineError("--reasoning-effort is supported only for Fireworks GLM-5.3-Flash")
    # The pinned cookbook exposes the native preamble through this field,
    # while its renderer factory accepts no reasoning-effort argument.
    renderer._initial_prompt_text = f"<|system|>Reasoning Effort: {effort.capitalize()}"
    return renderer


def _tokenizer_template_hash(tokenizer: Any, *, allow_missing: bool = False) -> str:
    from smithtune.hf_rendering import template_sha256

    if allow_missing and getattr(tokenizer, "chat_template", None) is None:
        # Python-backed formatters are identified by the tokenizer commit and
        # cookbook revision; there is no Jinja template to fingerprint.
        return ""
    try:
        template = tokenizer.get_chat_template()
    except (AttributeError, ValueError) as exc:
        raise PipelineError("the selected tokenizer has no usable official chat template") from exc
    if not isinstance(template, str) or not template:
        raise PipelineError("the selected tokenizer has no usable official chat template")
    return template_sha256(template)


def resolve_rendering_model(model: ModelSpec) -> ModelSpec:
    """Download the selected assets and save immutable identities before data access."""
    resolved_renderer_name(model)
    if re.fullmatch(r"[0-9a-f]{40}", model.tokenizer_revision) is None:
        try:
            from huggingface_hub import HfApi

            revision = HfApi().model_info(model.tokenizer_model, revision=model.tokenizer_revision).sha
        except Exception as exc:
            raise PipelineError(
                "could not resolve the tokenizer revision; check Hub connectivity and the local cache"
            ) from exc
        if not isinstance(revision, str) or re.fullmatch(r"[0-9a-f]{40}", revision) is None:
            raise PipelineError("Hugging Face returned no immutable tokenizer revision")
        model = replace(model, tokenizer_revision=revision)
    renderer = load_training_renderer(model)
    if model.provider == "tinker":
        # tml-renderers formats in code and bundles its tokenizers; the
        # package version in rendering_version identifies both.
        return replace(model, template_sha256="", rendering_version=rendering_version(model))
    return replace(
        model,
        template_sha256=_tokenizer_template_hash(
            renderer.tokenizer,
            allow_missing=model.renderer in {"kimi_k3", "deepseek_v4", "hf_prefix_kimi_k3"},
        ),
        rendering_version=rendering_version(model),
    )


def render_row_tokens(
    row: dict[str, Any], model: ModelSpec, *, renderer: Any,
    include_loss_mask: bool = False, reduction: str = "mean",
) -> list[Any]:
    """Render every assistant once with its tools and zero loss on history."""
    from smithtune.bindings import training_targets

    _validate_renderer_messages(row["messages"], model)
    result = []
    for target in training_targets(row):
        if model.provider in TOKEN_RENDERED_PROVIDERS:
            datums = renderer.render(target["messages"], tools=target["tools"], final_target=True)
        else:
            datums = render_fireworks_target(target, renderer, include_loss_mask=include_loss_mask, reduction=reduction)
        if not datums or any(not any(float(w) > 0 for w in datum.token_weights) for datum in datums):
            raise PipelineError(f"assistant message {target['message_index']} rendered no target tokens")
        result.extend(datums)
    if not result:
        raise PipelineError("conversation rendered no training target")
    return result


def render_fireworks_target(target, renderer, *, include_loss_mask=False, reduction="mean"):
    from training.utils import render_messages_to_datums

    # The pinned cookbook explicitly switches to CUSTOMIZED for these flags.
    # This works for both extension renderers and native multi-datum renderers.
    messages = [{**m, "trainable": i == len(target["messages"]) - 1} for i, m in enumerate(target["messages"])]
    result = render_messages_to_datums(messages, renderer=renderer, train_on_what="last_assistant_message",
                                      tools=target["tools"], include_loss_mask=include_loss_mask, reduction=reduction)
    return result if isinstance(result, list) else [result]


@dataclass(frozen=True)
class TokenSequence:
    """One trainer sequence and the lengths of the per-target datums merged into it."""

    token_ids: list[int]
    token_weights: list[float]
    datum_ends: list[int]


def coalesce_nested_datums(datums: list[Any]) -> list[TokenSequence]:
    """Merge one conversation's consecutive datums while each is a prefix of the next.

    A causal model scores a position from the tokens before it, so one pass over
    the longest datum with every target's loss gives the same token-level losses
    as the separate datums. A datum joins the previous one only when it repeats
    those tokens exactly and puts no loss on them; anything else, such as changed
    tools or a template that rewrites history, starts a new sequence.
    """
    sequences: list[TokenSequence] = []
    current: TokenSequence | None = None
    for datum in datums:
        tokens = list(datum.token_ids)
        weights = [float(weight) for weight in datum.token_weights]
        if not tokens or len(tokens) != len(weights):
            raise PipelineError("rendered tokens and loss weights must have equal nonzero length")
        if current is not None:
            size = len(current.token_ids)
            if size < len(tokens) and tokens[:size] == current.token_ids and not any(weights[:size]):
                current = TokenSequence(tokens, current.token_weights + weights[size:], [*current.datum_ends, len(tokens)])
                continue
            sequences.append(current)
        current = TokenSequence(tokens, weights, [len(tokens)])
    if current is not None:
        sequences.append(current)
    return sequences


def expand_token_sequence(sequence: TokenSequence) -> list[TokenSequence]:
    """Return the per-target datums a sequence was merged from, in order."""
    datums = []
    start = 0
    for end in sequence.datum_ends:
        weights = [0.0] * start + sequence.token_weights[start:end]
        datums.append(TokenSequence(sequence.token_ids[:end], weights, [end]))
        start = end
    return datums


def validate_reasoning_support(model: ModelSpec) -> None:
    """Require a target and renderer with verified structured-reasoning support."""
    if not model.supports_reasoning_content:
        raise PipelineError(
            f"model {model.name} does not support reasoning content; use reasoning_policy='omit'"
        )
    if resolved_renderer_name(model) not in {
        "qwen3_8_preserved", "kimi_k3", "hf_assistant", "deepseek_v4", "muse_glimmer",
        "hf_prefix_kimi_k3", "hf_prefix_qwen3_5", "hf_prefix_glm53_flash",
        "tml_qwen3_8", "tml_qwen3_5", "tml_nemotron3", "tml_nemotron3_ultra",
        "glm53_flash_preserve_thinking",
    }:
        raise PipelineError(
            f"renderer {model.renderer} has no verified reasoning-content adapter; "
            "use reasoning_policy='omit'"
        )


def resolved_renderer_name(model: ModelSpec) -> str:
    """Validate an explicit thinking-history mode against the renderer registry."""
    if model.provider == "tinker":
        from smithtune.tml_rendering import validate_tml_model

        validate_tml_model(model)
        return model.renderer
    if uses_hf_renderer(model):
        from smithtune.hf_rendering import validate_hf_model
        from smithtune.native_rendering import NATIVE_MODELS, validate_native_model

        if model.renderer in NATIVE_MODELS:
            validate_native_model(model)
        else:
            validate_hf_model(model)
        return model.renderer
    mode = getattr(model, "thinking_trace_history_mode", "")
    if not mode:
        return model.renderer
    try:
        from training.utils.supervised import resolve_renderer_plan
    except ImportError as exc:
        raise PipelineError("training dependencies are missing; reinstall using the installation command in the README, then run smithtune doctor") from exc
    try:
        return resolve_renderer_plan(
            model.tokenizer_model,
            model.renderer,
            thinking_trace_history_mode=mode,
        ).renderer_name
    except ValueError as exc:
        raise PipelineError(f"invalid renderer/history configuration: {exc}") from exc


def validate_model_context(
    rows: list[dict[str, Any]],
    model: ModelSpec,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, int]]:
    """Render all rows and reject complete examples above the model limit."""
    renderer = load_training_renderer(model)
    from smithtune.bindings import training_targets

    has_tools = any(target["tools"] for row in rows for target in training_targets(row))
    if has_tools and not model.requires_tool_declarations:
        raise PipelineError(
            f"model profile {model.name} does not require tool declarations for a tool-enabled dataset"
        )
    if has_tools and model.provider == "fireworks":
        from training.utils.supervised import renderer_declares_tools

        if not renderer_declares_tools(renderer):
            raise PipelineError(f"renderer {model.renderer} cannot declare tools required by model profile {model.name}")
    accepted: list[dict[str, Any]] = []
    rejected: list[dict[str, Any]] = []
    rendered_count = assistant_targets = context_tokens = target_tokens = max_context = 0
    for row in rows:
        try:
            rendered_items = render_row_tokens(row, model, renderer=renderer)
        except (ValueError, PipelineError) as exc:
            rejected.append(
                {
                    "code": "renderer_incompatible_trajectory_excluded",
                    "example_id": row["_source"]["example_id"],
                    "source_scope": row["_source"]["source_scope"],
                    "source_scope_id": row["_source"]["source_scope_id"],
                    "reason": str(exc),
                }
            )
            continue
        if not rendered_items:
            raise PipelineError(f"example {row['_source']['example_id']} rendered no training datum")
        row_context = row_targets = 0
        row_max_context = 0
        for item in rendered_items:
            count = len(item.token_ids)
            targets = sum(float(weight) > 0 for weight in item.token_weights)
            if targets == 0:
                raise PipelineError(f"example {row['_source']['example_id']} has no target tokens")
            row_context += count
            row_targets += targets
            row_max_context = max(row_max_context, count)
        if row_max_context > model.max_seq_len:
            rejected.append(
                {
                    "example_id": row["_source"]["example_id"],
                    "source_scope": row["_source"]["source_scope"],
                    "source_scope_id": row["_source"]["source_scope_id"],
                    "rendered_tokens": row_max_context,
                    "context_limit": model.max_seq_len,
                    "reason": "rendered example exceeds model context limit",
                }
            )
            continue
        accepted.append(row)
        rendered_count += len(rendered_items)
        assistant_targets += sum(1 for _ in training_targets(row))
        context_tokens += row_context
        target_tokens += row_targets
        max_context = max(max_context, row_max_context)
    return accepted, rejected, {
        "rendered_datums": rendered_count,
        "assistant_targets": assistant_targets,
        "context_tokens": context_tokens,
        "target_tokens": target_tokens,
        "max_context_tokens": max_context,
        "rejected_examples": len(rejected),
    }


def replay_prompt(messages, tools, model: ModelSpec, renderer):
    """Use the same model-specific prompt for context checks and sampling."""
    from training.utils.supervised import build_tool_prefixed_messages

    normalized = build_tool_prefixed_messages(messages, renderer=renderer, tools=tools)
    return renderer.build_generation_prompt(normalized)


def validate_replay_context(
    cases: list[dict[str, Any]],
    model: ModelSpec,
    max_output_tokens: int = DEFAULT_REPLAY_MAX_TOKENS,
    *,
    max_seq_len: int | None = None,
    reasoning_policy: str = "omit",
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Reject complete replay cases that cannot fit the model context."""
    if max_output_tokens < 1:
        raise PipelineError("max output tokens must be positive")
    if max_seq_len is not None and (isinstance(max_seq_len, bool) or not isinstance(max_seq_len, int) or max_seq_len < 1):
        raise PipelineError("serving context must be a positive integer")
    context_limit = min(model.max_seq_len, max_seq_len) if max_seq_len is not None else model.max_seq_len
    renderer = load_training_renderer(model)
    if model.provider == "tinker":
        from smithtune.tml_rendering import configure_replay_reasoning

        configure_replay_reasoning(renderer, reasoning_policy)
    has_tools = any(case.get("tools") for case in cases)
    if has_tools and not model.requires_tool_declarations:
        raise PipelineError(
            f"model profile {model.name} does not require tool declarations for tool-enabled replay"
        )
    if model.provider == "fireworks":
        from training.utils.supervised import renderer_declares_tools

        if has_tools and not renderer_declares_tools(renderer):
            raise PipelineError(f"renderer {model.renderer} cannot declare tools required by model profile {model.name}")
    accepted: list[dict[str, Any]] = []
    rejected: list[dict[str, Any]] = []
    for case in cases:
        _validate_renderer_messages(case["messages"], model)
        if model.provider in TOKEN_RENDERED_PROVIDERS:
            prompt_tokens = len(renderer.prompt_tokens(case["messages"], tools=case.get("tools")))
        else:
            prompt_tokens = len(replay_prompt(case["messages"], case.get("tools"), model, renderer).to_ints())
        if prompt_tokens + max_output_tokens > context_limit:
            rejected.append(
                {
                    "id": case["id"],
                    "example_id": case["example_id"],
                    "source_scope": case.get("source_scope"),
                    "source_scope_id": case.get("source_scope_id"),
                    "prompt_tokens": prompt_tokens,
                    "max_output_tokens": max_output_tokens,
                    "context_limit": context_limit,
                    "reason": "replay prompt and output budget exceed model context limit",
                }
            )
            continue
        accepted.append({**case, "prompt_tokens": prompt_tokens})
    return accepted, rejected


def _validate_renderer_messages(messages: list[dict[str, Any]], model: ModelSpec) -> None:
    if model.renderer != "muse_glimmer":
        return
    if not any(message.get("role") == "system" for message in messages):
        # Muse otherwise injects today's date, changing tokens between
        # preparation, training, and serving on different days.
        raise PipelineError("Muse Glimmer requires an explicit system message for reproducible rendering")
    for index, message in enumerate(messages):
        if message.get("role") != "assistant" or not message.get("tool_calls"):
            continue
        if message.get("content"):
            raise PipelineError("Muse Glimmer cannot preserve visible assistant text alongside tool calls")
        if index + 1 < len(messages) and messages[index + 1].get("role") == "assistant":
            raise PipelineError("Muse Glimmer cannot preserve a tool-call stop before a consecutive assistant message")
