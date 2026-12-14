"""Cloud-independent HF/PEFT SFT recipe with explicit SmithTune token masks.

The default TRL backend and reference Torch loop share rendering, LoRA,
validation and exports. Cloud adapters only stage files and run this recipe.
"""

from __future__ import annotations

from dataclasses import dataclass
import json
import math
from pathlib import Path
from typing import TYPE_CHECKING
import random
import re
import shutil
import time

from smithtune.artifacts import _json_dump, _load_json
from smithtune.providers.base import ModelSpec, PipelineError
from smithtune.training.engines import HF_PEFT, QWEN_DECODER, resolve_recipe
from smithtune.training.contracts import EVALUATION_REQUEST_FILE, OPTIONAL_BUNDLE_FILES, PREPARED_FILES, TOKEN_BUNDLE_FILES, describe_sft_job, load_prepared, model_revision, sha256_file, write_artifact_manifest, WorkerSettings
from smithtune.rendering import load_training_renderer, render_row_tokens


if TYPE_CHECKING:
    from smithtune.hf_rendering import TokenDatum


def to_trainer_example(datum: TokenDatum, *, max_seq_len: int) -> dict[str, list[int]]:
    """Preserve rendered tokens and target masks; the causal model shifts labels.

    Padding and sequence packing are not performed here. A collator must mask
    any padding it adds, and must preserve these explicit labels.
    """
    if type(max_seq_len) is not int or max_seq_len < 1:
        raise PipelineError("max_seq_len must be a positive integer")
    tokens = datum.token_ids
    weights = datum.token_weights
    if not tokens or len(tokens) != len(weights):
        raise PipelineError("rendered tokens and loss weights must have equal nonzero length")
    if any(type(token) is not int or token < 0 for token in tokens):
        raise PipelineError("rendered token IDs must be nonnegative integers")
    if any(type(weight) not in (int, float) or weight not in (0, 1) for weight in weights):
        raise PipelineError("HF SFT requires binary rendered loss weights")
    if len(tokens) > max_seq_len:
        raise PipelineError("rendered target exceeds max_seq_len; reject its whole trajectory")
    if not any(weights[1:]):
        raise PipelineError("rendered target has no supervised tokens after causal shifting")
    return {
        "input_ids": list(tokens),
        "attention_mask": [1] * len(tokens),
        "labels": [token if weight else -100 for token, weight in zip(tokens, weights, strict=True)],
    }


IGNORE_INDEX = -100
_STAGE = "startup"


def report_stage(stage: str) -> None:
    """Only controlled stage names, never data or arbitrary exception text."""
    global _STAGE
    _STAGE = stage
    print(json.dumps({"smithtune_event": "stage", "stage": stage}), flush=True)


def gpu_diagnostics() -> dict:
    try:
        import torch

        result = {"torch": torch.__version__, "cuda_runtime": torch.version.cuda,
                  "cuda_available": torch.cuda.is_available()}
        try:
            # Qwen3.5 linear-attention layers use these kernels when present; otherwise the slower torch path.
            from transformers.utils.import_utils import is_causal_conv1d_available, is_flash_linear_attention_available

            result.update(flash_linear_attention=is_flash_linear_attention_available(),
                          causal_conv1d=is_causal_conv1d_available())
        except Exception as exc:
            result["kernel_inspection_error_type"] = type(exc).__name__
        if result["cuda_available"]:
            properties = torch.cuda.get_device_properties(0)
            result.update(gpu_name=properties.name, gpu_total_bytes=properties.total_memory,
                          compute_capability=list(torch.cuda.get_device_capability(0)),
                          compiled_architectures=torch.cuda.get_arch_list(),
                          allocated_bytes=torch.cuda.memory_allocated(0),
                          peak_allocated_bytes=torch.cuda.max_memory_allocated(0))
        return result
    except Exception as exc:
        return {"inspection_error_type": type(exc).__name__}


def failure_diagnostics(exc: Exception) -> dict:
    # Match messages internally to a fixed vocabulary. Raw exception strings,
    # source lines, frame locals, URLs and credential-bearing values stay private.
    message = str(exc).lower()
    kind = "unclassified"
    patterns = (
        ("out of memory", "out_of_memory"),
        ("cannot copy out of meta tensor", "unmaterialized_model_tensor"),
        ("no kernel image", "cuda_kernel_compatibility"),
        ("invalid device function", "cuda_kernel_compatibility"),
        ("driver on your system is too old", "cuda_driver_compatibility"),
        ("failed to find c compiler", "runtime_compiler_required"),
        ("same dtype", "mixed_tensor_dtypes"),
        ("expected scalar type", "mixed_tensor_dtypes"),
        ("same device", "mixed_tensor_devices"),
        ("does not require grad", "missing_gradient_graph"),
        ("doesn't require grad", "missing_gradient_graph"),
        ("recomputed tensors", "checkpoint_recomputation_mismatch"),
        ("non-finite", "non_finite_gradient"),
        ("cudnn", "cudnn_runtime"),
    )
    for needle, value in patterns:
        if needle in message:
            kind = value
            break
    frames = []
    current = exc.__traceback__
    while current is not None:
        module = current.tb_frame.f_globals.get("__name__", "")
        function = current.tb_frame.f_code.co_name
        if (module == "__main__" or module.startswith(("smithtune.", "torch.", "triton.", "transformers.", "peft.", "accelerate."))):
            if re.fullmatch(r"[A-Za-z0-9_.]+", module) and re.fullmatch(r"[A-Za-z0-9_<>]+", function):
                frames.append({"module": module, "function": function, "line": current.tb_lineno})
        current = current.tb_next
    own = [frame for frame in frames if frame["module"].startswith("smithtune.") or frame["module"] == "__main__"][:4]
    stack = own + [frame for frame in frames[-12:] if frame not in own]
    return {"smithtune_event": "failure", "stage": _STAGE, "error_type": type(exc).__name__,
            "error_kind": kind, "stack": stack, "runtime": gpu_diagnostics()}


@dataclass(frozen=True)
class Example:
    input_ids: list[int]
    labels: list[int]

    @property
    def active_tokens(self) -> int:
        # HF causal-LM losses shift labels internally. Position zero has no
        # preceding prediction, and must not enter the normalization denominator.
        return sum(label != IGNORE_INDEX for label in self.labels[1:])


def as_example(datum, max_seq_len: int) -> Example:
    value = to_trainer_example(datum, max_seq_len=max_seq_len)
    return Example(value["input_ids"], value["labels"])


def render_conversations(rows, model: ModelSpec, renderer) -> list[list[Example]]:
    result = []
    for row in rows:
        try:
            examples = [as_example(item, model.training_context_limit) for item in render_row_tokens(
                row, model, renderer=renderer, include_loss_mask=True, reduction="none",
            )]
            if not examples:
                raise PipelineError("renderer produced no datums")
        except PipelineError as exc:
            raise PipelineError(f"example {row.get('_source', {}).get('example_id', 'unknown')}: {exc}") from exc
        result.append(examples)
    return result


def token_conversations(input_dir: Path, split: str, spec: ModelSpec, *, single_pass: bool) -> list[list[Example]]:
    """Training examples from the bundle's token files; nothing is rendered in the worker.

    Without single pass, each sequence is expanded back into the per-target
    datums it was merged from.
    """
    from smithtune.rendering import expand_token_sequence
    from smithtune.training.tokens import iter_token_split

    limit = spec.training_context_limit
    return [[as_example(item, limit) for sequence in conversation
             for item in ([sequence] if single_pass else expand_token_sequence(sequence))]
            for conversation in iter_token_split(input_dir / "tokens", split, max_seq_len=limit)]


def read_bundle(input_dir: Path):
    bundle = _load_json(input_dir / "bundle.json")
    if not isinstance(bundle, dict) or bundle.get("schema_version") not in (1, 2):
        raise PipelineError("unsupported training bundle version")
    files = bundle.get("files")
    # Version 2 also ships the rendered token files; version 1 is rendered here.
    required = {*PREPARED_FILES, *(TOKEN_BUNDLE_FILES if bundle["schema_version"] == 2 else ())}
    if (not isinstance(files, dict) or not required <= set(files)
            or not set(files) - required <= {*OPTIONAL_BUNDLE_FILES, EVALUATION_REQUEST_FILE}):
        raise PipelineError("bundle must identify every prepared file and only known optional files")
    for name, expected in files.items():
        path = input_dir / ("prepared" if name in PREPARED_FILES else ".") / name
        if sha256_file(path) != expected:
            raise PipelineError(f"training bundle checksum mismatch: {name}")
    if bundle["schema_version"] == 2:
        from smithtune.training.tokens import TOKEN_SPLITS, read_token_manifest

        if bundle.get("engine") != HF_PEFT.identity():
            raise PipelineError(f"bundle was staged for a different training engine; this worker is {HF_PEFT.name}")

        tokens = read_token_manifest(input_dir / "tokens")
        if (tokens.get("prepared_sha256") != {name: files[name] for name in PREPARED_FILES}
                or any(tokens["files"][f"{split}.jsonl"] != files[f"tokens/{split}.jsonl"] for split in TOKEN_SPLITS)):
            raise PipelineError("token files were not rendered from this bundle's prepared data")
    manifest, rows = load_prepared(input_dir)
    raw = dict(bundle["settings"])
    rank = raw.pop("lora_rank")
    if isinstance(rank, bool) or not isinstance(rank, int) or rank < 1:
        raise PipelineError("invalid LoRA rank")
    settings = WorkerSettings(**raw)
    settings.validate()
    spec = ModelSpec(**manifest["model"])
    resolve_recipe(spec.name, engine=HF_PEFT.name)
    # Optional for old pilot bundles. New descriptions must match the exact
    # implemented recipe; a descriptive contract cannot silently change it.
    if "training" in bundle:
        training = bundle["training"]
        if not isinstance(training, dict):
            raise PipelineError("invalid training specification")
        expected = describe_sft_job(
            spec, settings, lora_rank=rank, prepared_manifest_uri=training.get("prepared_manifest_uri"),
        )
        # Earlier 0.8B test bundles recorded their shared 9B tokenizer revision
        # in this field. Loading still uses only the pinned 0.8B weight revision.
        if spec.name == "qwen3p5-0p8b-test" and training.get("model_revision") == spec.tokenizer_revision:
            expected["model_revision"] = spec.tokenizer_revision
        if training != expected:
            raise PipelineError("training specification does not match the worker's model/settings/LoRA recipe")
    return bundle, spec, rows, settings, rank


def load_base_model(spec: ModelSpec, device: str):
    """Share the same pinned model and architecture check for SFT and every reload."""
    import torch
    from transformers import AutoModelForCausalLM, AutoModelForImageTextToText

    recipe = resolve_recipe(spec.name, engine=HF_PEFT.name)
    if spec.base_model != recipe.model.base_model:
        raise PipelineError("base model differs from the training recipe")
    loader = AutoModelForCausalLM if recipe.decoder.causal_lm else AutoModelForImageTextToText
    model = loader.from_pretrained(
        spec.base_model, revision=recipe.weight_revision, trust_remote_code=False,
        dtype=torch.float32 if device == "cpu" else torch.bfloat16, attn_implementation="sdpa",
    )
    if model.config.model_type != recipe.decoder.model_type:
        raise PipelineError(f"expected {recipe.decoder.model_type} architecture for {spec.name}")
    return model


def configure_lora(model, rank: int, targets: str = "attention", *, decoder=QWEN_DECODER):
    from peft import LoraConfig, get_peft_model

    # Decoder-layer projections of the language model only: never the vision
    # encoder, embeddings or lm_head (the chunked loss reads the head directly).
    suffixes = decoder.target_sets[targets]
    endings = tuple("." + suffix for suffix in suffixes)
    targets = [name for name, _ in model.named_modules()
               if decoder.module_scope in name and name.endswith(endings)]
    if not all(any(name.endswith("." + suffix) for name in targets) for suffix in decoder.target_sets["attention"]):
        raise PipelineError(f"{decoder.model_type} decoder projections missing for the requested LoRA recipe")
    return get_peft_model(model, LoraConfig(
        r=rank, lora_alpha=2 * rank, lora_dropout=0.0, bias="none",
        task_type="CAUSAL_LM", target_modules=targets,
    ))


def enable_chunked_loss(model) -> None:
    """Score only supervised positions, in checkpointed chunks, never full logits.

    TRL patches the model's forward the same way for its own backend; applying
    it here keeps the reference loop, validation and benchmarks on one objective.
    Generation and label-free calls still use the original forward.
    """
    from trl.trainer.sft_trainer import _CHUNKED_LM_HEAD_CHUNK_SIZE, _patch_chunked_ce_lm_head

    target = model.get_base_model() if hasattr(model, "get_base_model") else model
    if getattr(target, "_smithtune_chunked_loss", False):
        return
    _patch_chunked_ce_lm_head(target, chunk_size=_CHUNKED_LM_HEAD_CHUNK_SIZE, is_vlm=hasattr(target.config, "vision_config"))
    target._smithtune_chunked_loss = True


def _loss(model, example: Example, device):
    import torch

    ids = torch.tensor([example.input_ids], dtype=torch.long, device=device)
    labels = torch.tensor([example.labels], dtype=torch.long, device=device)
    result = model(input_ids=ids, attention_mask=torch.ones_like(ids), labels=labels, use_cache=False)
    loss = result.loss
    if loss is None or loss.ndim != 0 or not torch.isfinite(loss).item():
        raise PipelineError("training returned a missing or non-finite scalar loss")
    return loss


def out_of_time(deadline: float | None, record: dict, *, clock=time.monotonic) -> bool:
    """True when another epoch like the last one would run past the deadline.

    A job killed mid-epoch exports nothing, so the worker stops after the last
    epoch it can finish and exports the best one.
    """
    return deadline is not None and clock() + 1.2 * (record["train_seconds"] + record["validation_seconds"]) >= deadline


def train_loop(model, train_rows: list[list[Example]], validation_rows: list[list[Example]],
               settings: WorkerSettings, *, device, on_epoch=None, deadline: float | None = None) -> dict:
    """Accumulate token-normalized gradients without concatenating conversations.

    A microbatch is one rendered datum. The final partial group is normalized
    using its actual active-token count, not the nominal effective batch size.
    Numerical identity with the providers' private optimizer implementations is
    not assumed; token masks and the explicit loss objective are testable here.
    """
    import torch

    settings.validate()
    if not train_rows or not validation_rows or any(not row for row in [*train_rows, *validation_rows]):
        raise PipelineError("training and validation need nonempty rendered conversations")
    parameters = [p for p in model.parameters() if p.requires_grad]
    if not parameters:
        raise PipelineError("model has no trainable parameters")
    optimizer = torch.optim.AdamW(parameters, lr=settings.learning_rate, weight_decay=0.0)
    best_loss = patience_loss = math.inf
    best_epoch = stale_epochs = steps = 0
    history = []
    stopped_early = None
    for epoch in range(1, settings.max_epochs + 1):
        ordered = list(train_rows)
        random.Random(settings.seed + epoch - 1).shuffle(ordered)
        examples = [item for row in ordered for item in row]
        model.train()
        train_sum = train_count = 0
        epoch_started = time.monotonic()
        for start in range(0, len(examples), settings.batch_size):
            group = examples[start:start + settings.batch_size]
            denominator = sum(example.active_tokens for example in group)
            optimizer.zero_grad(set_to_none=True)
            for example in group:
                loss = _loss(model, example, device)
                (loss * (example.active_tokens / denominator)).backward()
                train_sum += float(loss.detach()) * example.active_tokens
                train_count += example.active_tokens
            # Abort instead of exporting an adapter corrupted by overflow.
            torch.nn.utils.clip_grad_norm_(parameters, 1.0, error_if_nonfinite=True)
            optimizer.step()
            steps += 1
            print(json.dumps({"smithtune_event": "optimizer_step", "step": steps}), flush=True)
        validation_started = time.monotonic()
        model.eval()
        val_sum = val_count = 0
        with torch.no_grad():
            for row in validation_rows:
                for example in row:
                    loss = _loss(model, example, device)
                    val_sum += float(loss) * example.active_tokens
                    val_count += example.active_tokens
        validation_loss = val_sum / val_count
        improved = validation_loss < best_loss
        if improved:
            best_loss, best_epoch = validation_loss, epoch
        if validation_loss < patience_loss - settings.early_stopping_min_delta:
            patience_loss, stale_epochs = validation_loss, 0
        else:
            stale_epochs += 1
        record = {
            "epoch": epoch, "train_loss": train_sum / train_count, "validation_loss": validation_loss,
            "optimizer_steps": steps, "new_best": improved, "train_target_tokens": train_count,
            "validation_target_tokens": val_count,
            "train_seconds": round(validation_started - epoch_started, 3),
            "validation_seconds": round(time.monotonic() - validation_started, 3),
        }
        history.append(record)
        state = {
            "schema_version": 1, "completed_epoch": epoch, "optimizer_steps": steps,
            "best_epoch": best_epoch, "best_validation_loss": best_loss,
            "patience_loss": patience_loss, "stale_epochs": stale_epochs,
            "torch_rng_state": torch.get_rng_state(),
            "cuda_rng_states": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else [],
            "optimizer": optimizer.state_dict(),
        }
        if on_epoch:
            on_epoch(record, state)
        print(f"epoch={epoch} train_loss={record['train_loss']:.6f} validation_loss={validation_loss:.6f}", flush=True)
        if settings.early_stopping_patience is not None and stale_epochs >= settings.early_stopping_patience:
            break
        if epoch < settings.max_epochs and out_of_time(deadline, record):
            stopped_early = "time_budget"
            break
    return {"best_epoch": best_epoch, "best_validation_loss": best_loss, "epochs": history, "optimizer_steps": steps,
            **({"stopped_early": stopped_early} if stopped_early else {})}


def heldout_loss(model, validation_rows: list[list[Example]], device) -> tuple[float, int]:
    """Token-weighted validation loss of the model as it stands, and the tokens it covers."""
    import torch

    model.eval()
    total = count = 0
    with torch.no_grad():
        for row in validation_rows:
            for example in row:
                total += float(_loss(model, example, device)) * example.active_tokens
                count += example.active_tokens
    return total / count, count


def run(input_dir: Path, model_dir: Path, checkpoint_dir: Path, *, device: str | None = None,
        deadline: float | None = None) -> dict:
    import torch
    from transformers import set_seed
    from smithtune.training.evaluation import read_evaluation

    report_stage("read_bundle")
    bundle, spec, rows, settings, rank = read_bundle(input_dir)
    evaluation = read_evaluation(input_dir, bundle)
    # The bundle decides the device: the planner chose it from the instance type.
    device = settings.device if device is None else device
    report_stage("cuda_preflight")
    if device != "cpu" and not torch.cuda.is_available():
        raise PipelineError("the training worker requires a CUDA GPU; unit smoke tests run the loop on CPU")
    if device != "cpu" and not torch.cuda.is_bf16_supported():
        raise PipelineError("the initial worker requires a GPU with bfloat16 support")
    print(json.dumps({"smithtune_event": "runtime", **gpu_diagnostics()}), flush=True)
    set_seed(settings.seed)
    # The tokenizer is still needed by the TRL backend and saved with the export.
    renderer = load_training_renderer(spec)
    if bundle["schema_version"] == 1:
        report_stage("rendering")
        train_rows = render_conversations(rows["train"], spec, renderer)
        validation_rows = render_conversations(rows["validation"], spec, renderer)
    else:
        report_stage("reading_tokens")
        train_rows = token_conversations(input_dir, "train", spec, single_pass=settings.single_pass)
        validation_rows = token_conversations(input_dir, "validation", spec, single_pass=settings.single_pass)
    report_stage("loading_model")
    base = load_base_model(spec, device)
    base.config.use_cache = False
    report_stage("configuring_lora")
    recipe = resolve_recipe(spec.name)
    model = configure_lora(base, rank, settings.lora_targets, decoder=recipe.decoder)
    report_stage("moving_model")
    model = model.to(device)
    report_stage("gradient_checkpointing")
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    if settings.trainer_backend != "trl":
        # TRL installs the same patch itself before training starts.
        enable_chunked_loss(model)
    model_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_dir.mkdir(parents=True, exist_ok=True)

    def save_epoch(record, state):
        destination = checkpoint_dir / f"epoch-{record['epoch']}"
        destination.mkdir(exist_ok=False)
        model.save_pretrained(destination / "adapter", safe_serialization=True, save_embedding_layers=False)
        torch.save(state, destination / "training-state.pt")
        # The complete marker is written last. Only a marked epoch is coherent.
        _json_dump(destination / "complete.json", {"record": record, "bundle": bundle})
        _json_dump(checkpoint_dir / "latest.json", {"epoch": record["epoch"]})
        # The adapter the export will select, synchronized before the final upload.
        _json_dump(checkpoint_dir / "selection.json", {"best_epoch": state["best_epoch"], "completed_epoch": record["epoch"]})

    report_stage("training")
    if settings.trainer_backend == "trl":
        from smithtune.training.trl_trainer import train
        result = train(model, train_rows, validation_rows, settings, device=device, on_epoch=save_epoch,
                       tokenizer=renderer.tokenizer, output_dir=checkpoint_dir / "trainer", deadline=deadline)
    else:
        result = train_loop(model, train_rows, validation_rows, settings, device=device, on_epoch=save_epoch,
                            deadline=deadline)
    # The same validation data without the adapter: a tuned model that scores
    # exactly like its base would make any later comparison meaningless.
    report_stage("base_validation")
    with model.disable_adapter():
        base_loss, heldout_tokens = heldout_loss(model, validation_rows, device)
    train_tokens = sum(len(item.input_ids) for group in train_rows for item in group)
    for record in result["epochs"]:
        if record.get("train_seconds"):
            record["train_tokens_per_second"] = round(train_tokens / record["train_seconds"], 1)
    report_stage("exporting")
    best = checkpoint_dir / f"epoch-{result['best_epoch']}" / "adapter"
    shutil.copytree(best, model_dir / "adapter")
    renderer.tokenizer.save_pretrained(model_dir / "tokenizer")
    base.config.save_pretrained(model_dir / "base_config")
    result.update({
        "provider": spec.provider, "schema_version": 2, "run_id": bundle["run_id"],
        "engine": HF_PEFT.identity(),
        "heldout": {"split": "validation", "tokens": heldout_tokens, "base_loss": base_loss,
                    "tuned_loss": result["best_validation_loss"]},
        # Training and answer generation share one forward path in this worker.
        "parity": {"status": "same_engine"},
        "base_model": spec.base_model, "base_model_revision": model_revision(spec),
        "artifact_type": "peft_lora_adapter", "adapter_path": "adapter",
        "bundle": bundle, "model": _load_json(input_dir / "prepared" / "manifest.json")["model"],
        "loss_reduction": "mean_over_active_tokens_per_optimizer_group",
        "loss_implementation": recipe.engine.loss,
        "trainer_backend": settings.trainer_backend,
        "lora_targets": settings.lora_targets,
        "lora_target_modules": list(recipe.decoder.target_sets[settings.lora_targets]), "lora_alpha": 2 * rank,
        "max_sequence_tokens": max(len(item.input_ids) for group in [*train_rows, *validation_rows] for item in group),
        "training_examples": {
            "source": "rendered_in_worker" if bundle["schema_version"] == 1 else "token_files",
            "single_pass": bundle["schema_version"] == 2 and settings.single_pass,
            "train_sequences": sum(len(group) for group in train_rows),
            "validation_sequences": sum(len(group) for group in validation_rows),
            "train_tokens": train_tokens,
        },
        "peak_cuda_memory_bytes": 0 if device == "cpu" else torch.cuda.max_memory_allocated(),
        "evaluation": {"status": "not_requested"} if evaluation is None else {"status": "pending"},
    })
    _json_dump(model_dir / "result.json", result)
    write_artifact_manifest(model_dir)
    if evaluation is not None:
        # Training is complete and exported; evaluation outcome is recorded separately.
        del model, base
        result["evaluation"] = evaluate_export(input_dir, model_dir, checkpoint_dir, spec, evaluation,
                                               device=device, deadline=deadline, bundle=bundle)
        _json_dump(model_dir / "result.json", result)
        write_artifact_manifest(model_dir)
    return result


def evaluate_export(input_dir: Path, model_dir: Path, checkpoint_dir: Path, spec: ModelSpec, evaluation, *,
                    device: str, deadline: float | None = None, adapter_dir: Path | None = None, legacy_cases=None,
                    bundle: dict | None = None) -> dict:
    """Generate base and tuned answers from the exported adapter; never raise."""
    import gc
    import shutil as _shutil
    import torch
    from smithtune.training.evaluation import evaluation_status, generate_predictions, read_requests, write_evaluation_summary

    settings, cases = evaluation
    durable = checkpoint_dir / "evaluation"
    durable.mkdir(parents=True, exist_ok=True)
    try:
        report_stage("evaluation_release_training_state")
        gc.collect()
        if device != "cpu":
            torch.cuda.empty_cache()
        report_stage("evaluation_reload_export")
        from peft import PeftModel
        from smithtune.training.inference import verify_loaded_adapter

        adapter_dir = adapter_dir or (model_dir / "adapter")
        # Bundled requests carry prompt token IDs; only older bundles are rendered and parsed here.
        requests = read_requests(input_dir, bundle or {}, cases, settings)
        renderer = load_training_renderer(spec) if requests is None else None
        base = load_base_model(spec, device).to(device)
        model = PeftModel.from_pretrained(base, adapter_dir, is_trainable=False).eval()
        verify_loaded_adapter(model, adapter_dir)
        report_stage("evaluation_generation")
        status = generate_predictions(model, renderer, spec, cases, settings, device=device,
                                      output_path=durable / "predictions.jsonl", deadline=deadline, legacy_cases=legacy_cases,
                                      requests=requests)
    except Exception as exc:
        diagnostic = failure_diagnostics(exc)
        print(json.dumps(diagnostic), flush=True)
        done = len(_safe_predictions(durable / "predictions.jsonl"))
        status = evaluation_status(done, 2 * len(cases), error_kind=diagnostic["error_kind"])
        status["failed_stage"] = diagnostic["stage"]
    report_stage("evaluation_export")
    write_evaluation_summary(durable / "evaluation.json", status, settings)
    exported = model_dir / "evaluation"
    if exported.exists():
        _shutil.rmtree(exported)
    exported.mkdir()
    for name in ("predictions.jsonl", "evaluation.json"):
        if (durable / name).exists():
            _shutil.copyfile(durable / name, exported / name)
    _shutil.copyfile(input_dir / "evaluation/cases.jsonl", exported / "cases.jsonl")
    _shutil.copyfile(input_dir / "evaluation/settings.json", exported / "settings.json")
    print(json.dumps({"smithtune_event": "evaluation", **status}), flush=True)
    return status


def run_evaluation_only(input_dir: Path, model_dir: Path, checkpoint_dir: Path, *, device: str | None = None,
                        deadline: float | None = None) -> dict:
    """Generate answers for a collected export without training; resumes saved answers."""
    import torch
    from smithtune.training.contracts import verify_artifact
    from smithtune.training.evaluation import read_evaluation

    report_stage("read_bundle")
    bundle, spec, _rows, settings, _rank = read_bundle(input_dir)
    device = settings.device if device is None else device
    evaluation = read_evaluation(input_dir, bundle)
    if evaluation is None:
        raise PipelineError("evaluation-only jobs need bundled evaluation cases")
    report_stage("verify_export")
    exported, exported_spec = verify_artifact(input_dir / "export")
    prepared_subset = {name: bundle["files"][name] for name in PREPARED_FILES}
    if {name: exported["bundle"]["files"].get(name) for name in PREPARED_FILES} != prepared_subset or exported_spec != spec:
        raise PipelineError("export does not match this bundle's prepared data and model")
    report_stage("cuda_preflight")
    if device != "cpu" and not torch.cuda.is_available():
        raise PipelineError("the evaluation worker requires a CUDA GPU unless the bundle selects cpu")
    print(json.dumps({"smithtune_event": "runtime", **gpu_diagnostics()}), flush=True)
    model_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    for path in sorted((input_dir / "export").rglob("*")):
        if path.is_file() and path.relative_to(input_dir / "export").parts[0] != "evaluation":
            target = model_dir / path.relative_to(input_dir / "export")
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(path, target)
    result = dict(exported)
    # The verified export records the original case-file hash. Only that exact
    # input can establish tool identity for predictions from older workers.
    original_cases_hash = exported["bundle"]["files"].get("evaluation/cases.jsonl")
    legacy_cases = evaluation[1] if original_cases_hash == bundle["files"]["evaluation/cases.jsonl"] else None
    result["evaluation"] = evaluate_export(input_dir, model_dir, checkpoint_dir, spec, evaluation, device=device,
                                           deadline=deadline, adapter_dir=input_dir / "export/adapter",
                                           legacy_cases=legacy_cases, bundle=bundle)
    result["evaluation_job"] = {"operation": "evaluation_only", "source_run_id": exported["run_id"]}
    _json_dump(model_dir / "result.json", result)
    write_artifact_manifest(model_dir)
    return result


def _safe_predictions(path: Path) -> dict:
    from smithtune.training.evaluation import load_predictions

    try:
        return load_predictions(path)
    except PipelineError:
        return {}
