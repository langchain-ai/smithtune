"""What a training engine supports: its models, adapter targets and limits.

An engine is the code that trains from a bundle's token files inside a job. One
exists today, the Transformers + PEFT + TRL worker in this package. A different
trainer brings its own image and gets its own profile here; the bundle names the
engine it was staged for, and a worker refuses any other.
"""
from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, replace
from types import MappingProxyType

from smithtune.providers.base import ModelSpec, PipelineError
from smithtune.providers.baseten.provider import MODEL_SPECS as BASETEN_MODELS


@dataclass(frozen=True)
class EngineProfile:
    name: str
    # Version of the bundle and result files this engine reads and writes.
    contract_version: int
    # Model profiles by alias, reusing the pinned tokenizer and formatter identity.
    models: Mapping[str, ModelSpec]
    # Pinned base-weight commits. A test profile's weights come from another repository.
    weight_revisions: Mapping[str, str]
    # Profiles that may run on CPU instances; pipeline tests only.
    cpu_models: frozenset[str]
    devices: tuple[str, ...]
    max_instances: int
    # Module-name suffixes adapted by each LoRA target set.
    lora_target_sets: Mapping[str, tuple[str, ...]]
    # Only modules whose path contains this are adapted: the language model's decoder layers.
    lora_module_scope: str
    # A projection every supported model has; without it the architecture is not the one validated.
    lora_required_suffix: str
    loss: str

    def identity(self) -> dict:
        return {"name": self.name, "contract": self.contract_version}

    def weight_revision(self, model_name: str) -> str:
        try:
            return self.weight_revisions[model_name]
        except KeyError as exc:
            raise PipelineError("unsupported open-training worker profile") from exc


_QWEN3P5_9B = BASETEN_MODELS["qwen3p5-9b"]

HF_PEFT = EngineProfile(
    name="hf-peft",
    contract_version=2,
    # The 0.8B checkpoint shares the 9B's tokenizer, chat template and vocabulary;
    # only the weights differ. It exists for CPU pipeline tests, not as a target.
    models=MappingProxyType({
        "qwen3p5-9b": _QWEN3P5_9B,
        "qwen3p5-0p8b-test": replace(_QWEN3P5_9B, name="qwen3p5-0p8b-test", base_model="Qwen/Qwen3.5-0.8B"),
    }),
    weight_revisions=MappingProxyType({
        "qwen3p5-9b": _QWEN3P5_9B.tokenizer_revision,
        "qwen3p5-0p8b-test": "2fc06364715b967f1860aea9cf38778875588b17",
    }),
    cpu_models=frozenset({"qwen3p5-0p8b-test"}),
    devices=("cpu", "cuda:0"),
    max_instances=1,
    # The vision encoder, embeddings and lm_head are never adapted: the chunked
    # loss reads the head weight directly and would silently drop an adapter on it.
    lora_target_sets=MappingProxyType({
        "attention": ("q_proj", "k_proj", "v_proj", "o_proj"),
        "all-linear": ("q_proj", "k_proj", "v_proj", "o_proj", "in_proj_qkv", "in_proj_z", "in_proj_b", "in_proj_a",
                       "out_proj", "gate_proj", "up_proj", "down_proj"),
    }),
    lora_module_scope=".language_model.layers.",
    lora_required_suffix="q_proj",
    loss="trl-chunked-nll;chunk=256;ignored-positions-skipped",
)
