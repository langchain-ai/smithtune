"""Offline model-to-engine selection. Importing profiles must not load a training SDK."""
from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, replace
from types import MappingProxyType

from smithtune.providers.base import ModelSpec, PipelineError
from smithtune.providers.baseten.provider import MODEL_SPECS as BASETEN_MODELS


@dataclass(frozen=True)
class EngineProfile:
    name: str
    contract_version: int
    devices: tuple[str, ...]
    max_instances: int
    loss: str

    def identity(self) -> dict:
        return {"name": self.name, "contract": self.contract_version}


HF_PEFT = EngineProfile(
    name="hf-peft", contract_version=2, devices=("cpu", "cuda:0"), max_instances=1,
    loss="trl-chunked-nll;chunk=256;ignored-positions-skipped",
)


@dataclass(frozen=True)
class DecoderProfile:
    model_type: str
    module_scope: str
    causal_lm: bool
    target_sets: Mapping[str, tuple[str, ...]]


# Both pinned checkpoints use Qwen3_5ForConditionalGeneration. Never adapt the
# vision encoder or lm_head: chunked loss reads the head's weight directly.
QWEN_DECODER = DecoderProfile(
    model_type="qwen3_5", module_scope=".language_model.layers.", causal_lm=False,
    target_sets=MappingProxyType({
        "attention": ("q_proj", "k_proj", "v_proj", "o_proj"),
        "all-linear": ("q_proj", "k_proj", "v_proj", "o_proj", "in_proj_qkv", "in_proj_z", "in_proj_b", "in_proj_a",
                       "out_proj", "gate_proj", "up_proj", "down_proj"),
    }),
)


@dataclass(frozen=True)
class TrainingRecipe:
    model: ModelSpec
    weight_revision: str
    engine: EngineProfile
    decoder: DecoderProfile
    allow_cpu: bool = False
    # Lower bound from the pinned architecture, excluding activations and optimizer state.
    bf16_weight_gib: float | None = None
    gpu_tested: bool = False


# LFM2 has both attention and short-convolution out_proj modules. Qualify
# the suffixes so the default attention recipe never adapts the convolution.
_LFM_ATTENTION = tuple(f"self_attn.{name}_proj" for name in ("q", "k", "v", "out"))
LFM_DECODER = DecoderProfile(
    model_type="lfm2", module_scope="model.layers.", causal_lm=True,
    target_sets=MappingProxyType({
        "attention": _LFM_ATTENTION,
        "all-linear": (
            *_LFM_ATTENTION, "conv.in_proj", "conv.out_proj", "feed_forward.w1", "feed_forward.w2", "feed_forward.w3",
        ),
    }),
)


_DENSE_TARGETS = MappingProxyType({
    "attention": ("q_proj", "k_proj", "v_proj", "o_proj"),
    "all-linear": ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"),
})
LLAMA_DECODER = DecoderProfile("llama", "model.layers.", True, _DENSE_TARGETS)
MINISTRAL_DECODER = DecoderProfile("mistral3", ".language_model.layers.", False, _DENSE_TARGETS)


def _small(name: str, repository: str, revision: str, renderer: str, decoder: DecoderProfile,
           context: int, *, gpu_tested: bool = False) -> TrainingRecipe:
    model = ModelSpec(
        name=name, provider="sagemaker", base_model=repository, tokenizer_model=repository,
        tokenizer_revision=revision, renderer=renderer, requires_tool_declarations=True,
        max_seq_len=context, trainer_max_seq_len=context,
    )
    return TrainingRecipe(model, revision, HF_PEFT, decoder, allow_cpu=True, gpu_tested=gpu_tested)


_NINE = BASETEN_MODELS["qwen3p5-9b"]
_LARGE = BASETEN_MODELS["qwen3p8-27b"]
_SMALL = replace(_NINE, name="qwen3p5-0p8b-test", base_model="Qwen/Qwen3.5-0.8B")
RECIPES = MappingProxyType({
    "lfm2p5-350m": _small(
        "lfm2p5-350m", "LiquidAI/LFM2.5-350M",
        "9921cd4d82c0e3986887aa4b376f9446729ef8a3", "hf_lfm2", LFM_DECODER, 128_000,
    ),
    "lfm2p5-1p2b-instruct": _small(
        "lfm2p5-1p2b-instruct", "LiquidAI/LFM2.5-1.2B-Instruct",
        "b9d816ab510f9a28dca37cb182e9da8b0226e13c", "hf_lfm2", LFM_DECODER, 128_000,
    ),
    "llama3p2-1b-instruct": _small(
        "llama3p2-1b-instruct", "unsloth/Llama-3.2-1B-Instruct",
        "5a8abab4a5d6f164389b1079fb721cfab8d7126c", "hf_llama32", LLAMA_DECODER, 131_072, gpu_tested=True,
    ),
    "llama3p2-3b-instruct": _small(
        "llama3p2-3b-instruct", "unsloth/Llama-3.2-3B-Instruct",
        "006f5dcd1393c3add266de40994ba96225e9689d", "hf_llama32", LLAMA_DECODER, 131_072,
    ),
    "ministral3-3b-instruct": _small(
        "ministral3-3b-instruct", "mistralai/Ministral-3-3B-Instruct-2512-BF16",
        "ef287ce8b4b5f858eaf679e9d6402265beb8624f", "hf_ministral3", MINISTRAL_DECODER, 262_144, gpu_tested=True,
    ),
    _NINE.name: TrainingRecipe(_NINE, _NINE.tokenizer_revision, HF_PEFT, QWEN_DECODER, gpu_tested=True),
    _LARGE.name: TrainingRecipe(_LARGE, _LARGE.tokenizer_revision, HF_PEFT, QWEN_DECODER, bf16_weight_gib=50.95),
    # The pipeline test shares the 9B tokenizer, but loads different weights.
    _SMALL.name: TrainingRecipe(_SMALL, "2fc06364715b967f1860aea9cf38778875588b17", HF_PEFT, QWEN_DECODER, allow_cpu=True),
})


def resolve_recipe(model_name: str, *, engine: str = "auto") -> TrainingRecipe:
    """Each registered model has one default. An explicit engine pin must match it."""
    try:
        recipe = RECIPES[model_name]
    except (KeyError, TypeError) as exc:
        raise PipelineError(f"unsupported open-training worker profile: {model_name!r}") from exc
    if engine not in ("auto", recipe.engine.name):
        raise PipelineError(f"{model_name} requires training engine {recipe.engine.name}, got {engine!r}")
    return recipe
