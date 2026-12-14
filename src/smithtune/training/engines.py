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
    target_sets: Mapping[str, tuple[str, ...]]


# Both pinned checkpoints use Qwen3_5ForConditionalGeneration. Never adapt the
# vision encoder or lm_head: chunked loss reads the head's weight directly.
QWEN_DECODER = DecoderProfile(
    model_type="qwen3_5", module_scope=".language_model.layers.",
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


_NINE = BASETEN_MODELS["qwen3p5-9b"]
_LARGE = BASETEN_MODELS["qwen3p8-27b"]
_SMALL = replace(_NINE, name="qwen3p5-0p8b-test", base_model="Qwen/Qwen3.5-0.8B")
RECIPES = MappingProxyType({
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
