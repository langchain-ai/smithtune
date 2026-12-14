"""Fireworks model configuration, SFT, checkpoint promotion, and serving."""

from __future__ import annotations

import json
import math
import os
import re
import shlex
import subprocess
import sys
import time
import uuid
import urllib.error
import urllib.request
from collections.abc import Callable
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from smithtune.artifacts import _json_dump, _load_json, _load_jsonl, _run, _utc_now
from smithtune.capabilities import open_without_redirects, preflight_model
from smithtune.doctor import MIN_FIRECTL_SHAPE_MATCH, firectl_version
from smithtune.dataset import (
    DEFAULT_TEST_FRACTION,
    DEFAULT_VALIDATION_FRACTION,
    _model_from_manifest,
    _prepared_split,
    prepare_dataset,
)
from smithtune.inference_contract import InferenceContract
from smithtune.models import resolve_model_options, resolve_prepared_model
from smithtune.providers.base import (
    CommonSFTSettings,
    ModelOptions,
    ModelSpec,
    PipelineError,
    ReasoningPolicy,
    TrainingOptions,
)
from smithtune.rendering import SFT_TARGET_POLICY, load_training_renderer, resolve_rendering_model

DEPLOYMENT_TIMEOUT_SECONDS = 1800
READY_POLL_SECONDS = 15

TRAINING_BASE_URL = "https://api.fireworks.ai/training/v1/serverless"
FIREWORKS_BASE_URL = "https://api.fireworks.ai"
INFERENCE_URL = "https://api.fireworks.ai/inference/v1/chat/completions"
COOKBOOK_COMMIT = "09bbe1170c804eb5e5d7e7286f0feeef4e26055a"
CLIENT_SOURCE = "fireworks-training-skill/2.0.0"
RESOURCE_ID = re.compile(r"^[a-z0-9](?:[a-z0-9-]{0,61}[a-z0-9])?$")
MODEL_SPECS = {
    "qwen3p8-27b": ModelSpec(
        name="qwen3p8-27b",
        base_model="accounts/fireworks/models/qwen3p8-27b",
        tokenizer_model="Qwen/Qwen3.8-27B",
        tokenizer_revision="1d4bf0f2ff6012fd82039f2fa52739d0dd7c60c0",
        renderer="qwen3_8_preserved",
        max_seq_len=131_072,
        thinking_trace_history_mode="preserved",
        supports_reasoning_content=True,
        requires_tool_declarations=True,
    ),
    "kimi-k3": ModelSpec(
        name="kimi-k3",
        base_model="accounts/fireworks/models/kimi-k3",
        tokenizer_model="moonshotai/Kimi-K3",
        tokenizer_revision="301be1b88c89c0d3a763da6301352cb8fe399e90",
        renderer="kimi_k3",
        supports_reasoning_content=True,
        max_seq_len=196_608,
        trust_remote_code=True,
        requires_tool_declarations=True,
    ),
    "deepseek-v4-flash-0731": ModelSpec(
        name="deepseek-v4-flash-0731",
        base_model="accounts/fireworks/models/deepseek-v4-flash-0731",
        tokenizer_model="deepseek-ai/DeepSeek-V4-Flash-0731",
        tokenizer_revision="7872f01b1d1fe23eabc4c98b48bffcef5a386062",
        renderer="deepseek_v4",
        max_seq_len=262_144,
        supports_reasoning_content=True,
        requires_tool_declarations=True,
    ),
    "muse-glimmer-30b": ModelSpec(
        name="muse-glimmer-30b",
        base_model="accounts/fireworks/models/muse-glimmer-30b",
        tokenizer_model="meta-models/Muse-Glimmer-30B",
        tokenizer_revision="a4e59da52a7bc87ae7251dd5545c0dd437c44b68",
        renderer="muse_glimmer",
        max_seq_len=131_072,
        supports_reasoning_content=True,
        requires_tool_declarations=True,
    ),
    "glm-5p3-flash": ModelSpec(
        name="glm-5p3-flash",
        base_model="accounts/fireworks/models/glm-5p3-flash",
        tokenizer_model="zai-org/GLM-5.3-Flash",
        tokenizer_revision="eb9eb208eb0d988989d07a6a12d0fdeb5f52574a",
        renderer="glm53_flash_preserve_thinking",
        reasoning_effort="max",
        max_seq_len=200_064,
        thinking_trace_history_mode="preserved",
        supports_reasoning_content=True,
        requires_tool_declarations=True,
    ),
}

DEFAULT_MODEL = MODEL_SPECS["qwen3p8-27b"]


@dataclass(frozen=True)
class SFTSettings(CommonSFTSettings):
    lora_rank: int | None = None
    lora_alpha: int = 32
    pipeline_depth: int = 4
    training_mode: str = "serverless"
    training_shape: str | None = None
    provisioning_timeout: float = 1800

    def validate(self) -> None:
        super().validate()
        if self.training_mode not in ("serverless", "dedicated"):
            raise PipelineError("training_mode must be serverless or dedicated")
        if self.training_mode != "dedicated" and (self.training_shape is not None or self.provisioning_timeout != 1800):
            raise PipelineError("--training-shape and --provisioning-timeout require --training-mode dedicated")
        if not math.isfinite(self.provisioning_timeout) or not 1 <= self.provisioning_timeout <= 7200:
            raise PipelineError("provisioning_timeout must be between 1 and 7200 seconds")
        if self.training_shape is not None:
            from smithtune.providers.fireworks.dedicated import validate_shape_name

            validate_shape_name(self.training_shape)
        if self.lora_rank is not None and self.lora_rank < 1:
            raise PipelineError("lora_rank must be positive")
        if self.lora_alpha < 1 or self.pipeline_depth < 1:
            raise PipelineError("lora_alpha and pipeline_depth must be positive")


def _require_confirm(value: bool, action: str, provider: str = "Fireworks") -> None:
    if not value:
        raise PipelineError(
            f"{action} changes {provider} resources or incurs cost; rerun with --confirm"
        )


def _set_skill_session(run_dir: Path | None = None) -> None:
    """Keep one Fireworks attribution ID across train, promote, and deploy."""
    if os.environ.get("FIREWORKS_SESSION_ID"):
        os.environ["FIREWORKS_CLIENT_SOURCE"] = CLIENT_SOURCE
        return
    if run_dir is not None:
        run_manifest = run_dir / "run.md"
        if run_manifest.is_file():
            match = re.search(
                r"^skill_session_id: ([0-9a-f-]{36})$",
                run_manifest.read_text(encoding="utf-8"),
                re.MULTILINE,
            )
            if match:
                os.environ["FIREWORKS_SESSION_ID"] = match.group(1)
    os.environ.setdefault("FIREWORKS_SESSION_ID", str(uuid.uuid4()))
    os.environ["FIREWORKS_CLIENT_SOURCE"] = CLIENT_SOURCE


def _write_run_md(
    path: Path,
    plan: dict[str, Any],
    phase: str,
    next_action: str,
) -> None:
    session_id = os.environ["FIREWORKS_SESSION_ID"]
    text = f"""# Fireworks training run

status: planned
phase: {phase}
updated_at_utc: {_utc_now()}
skill_session_id: {session_id}
skill_client_source: {CLIENT_SOURCE}

## Intent

task: Train {plan['base_model']} on LangSmith message trajectories.
method: training-api-{plan.get("training_mode", "serverless")}
success_metric: Held-out cross-entropy loss and perplexity are recorded.

## Resolved plan

approval: operator supplied `--confirm` for this stage

```json
{json.dumps(plan, indent=2, sort_keys=True)}
```

## Progress

next_action: {next_action}
"""
    path.write_text(text, encoding="utf-8")


def _checkpoint_time(row):
    try:
        parsed = datetime.fromisoformat((row.get("createTime") or "").replace("Z", "+00:00"))
        return (parsed if parsed.tzinfo else parsed.replace(tzinfo=UTC)).timestamp()
    except (ValueError, TypeError):
        return float("-inf")


def _session_checkpoint_rows(job_id: str):
    from fireworks.training.sdk import FireworksClient

    client = FireworksClient(
        api_key=os.environ["FIREWORKS_API_KEY"],
        base_url=FIREWORKS_BASE_URL,
        additional_headers={
            "X-Fireworks-Client-Source": CLIENT_SOURCE,
            "X-Fireworks-Session-Id": os.environ["FIREWORKS_SESSION_ID"],
        },
    )
    try:
        account_id = client.account_id
        rows = client.list_training_session_checkpoints(
            f"accounts/{account_id}/trainingSessions/{job_id}"
        )
    finally:
        client.close()
    return account_id, rows


def _promotable_checkpoint(rows, checkpoint_name, *, run_id=None):
    expected = (f"{run_id}-{checkpoint_name}", f"{run_id}:{checkpoint_name}") if run_id else (checkpoint_name,)
    # Full-parameter exports use a separate BASE name from hotload deltas.
    expected = (*expected, *(f"{name}-base" for name in expected))
    matching = [row for row in rows if isinstance(row.get("name"), str) and row.get("promotable")
                and re.sub(r"-[0-9a-f]{8}$", "", row["name"].rsplit("/", 1)[-1]) in expected]
    if not matching:
        raise PipelineError("Fireworks save has no matching promotable checkpoint")
    return max(matching, key=_checkpoint_time)["name"]


def _epoch_checkpoints(job_id: str, checkpoint_name, *, run_id, state_path) -> dict[str, str]:
    account_id, rows = _session_checkpoint_rows(job_id)
    if re.fullmatch(r"[a-z0-9][a-z0-9-]*", state_path):
        state_path = f"{account_id}/{run_id}/{state_path}"
    if not re.fullmatch(r"[a-zA-Z0-9_-]+/run-[0-9a-f]{32}/[a-zA-Z0-9_-]+", state_path):
        raise PipelineError("Fireworks save_state returned no fully qualified serverless restore identity")
    return {"resume_checkpoint": state_path,
            "promotable_checkpoint": _promotable_checkpoint(rows, checkpoint_name, run_id=run_id)}


def run_early_stopping(
    settings: SFTSettings,
    run_epoch: Callable[[int, str | None], dict[str, Any]],
    initial_checkpoint: str | None = None,
) -> dict[str, Any]:
    """Run epochs and select the checkpoint with the best validation loss."""
    settings.validate()
    history: list[dict[str, Any]] = []
    validations: list[dict[str, Any]] = []
    best: dict[str, Any] | None = None
    patience_loss = math.inf
    stale_epochs = 0
    checkpoint = initial_checkpoint
    for epoch in range(1, settings.max_epochs + 1):
        result = run_epoch(epoch, checkpoint)
        loss = result.get("eval_loss")
        if (
            not isinstance(loss, (int, float))
            or isinstance(loss, bool)
            or not math.isfinite(loss)
        ):
            raise PipelineError(f"epoch {epoch} returned no finite eval_loss")
        if not isinstance(result.get("resume_checkpoint"), str):
            raise PipelineError(f"epoch {epoch} returned no resume checkpoint")
        result = {**result, "epoch": epoch, "eval_loss": float(loss)}
        checks = result.pop("validations", [result])
        for check in checks:
            check_loss = check.get("eval_loss")
            if (not isinstance(check_loss, (int, float)) or isinstance(check_loss, bool)
                    or not math.isfinite(check_loss) or not isinstance(check.get("resume_checkpoint"), str)):
                raise PipelineError(f"epoch {epoch} returned an invalid saved validation")
            check = {**check, "epoch": epoch, "eval_loss": float(check_loss)}
            validations.append(check)
            if best is None or check["eval_loss"] < best["eval_loss"]:
                best = check
        history.append(result)
        checkpoint = result["resume_checkpoint"]
        # Patience tracks significant improvement independently of checkpoint selection.
        if result["eval_loss"] < patience_loss - settings.early_stopping_min_delta:
            patience_loss = result["eval_loss"]
            stale_epochs = 0
        else:
            stale_epochs += 1
            if settings.early_stopping_patience is not None and stale_epochs >= settings.early_stopping_patience:
                break
    assert best is not None
    return {
        "epochs": history,
        "validations": validations,
        "best": best,
        "stopped_early": len(history) < settings.max_epochs,
    }


def _validate_model(model: ModelSpec) -> None:
    model.validate()
    if model.provider != "fireworks" or not model.base_model.startswith(
        "accounts/fireworks/models/"
    ):
        raise PipelineError("Fireworks base model is invalid")
    if model.training_context_limit != model.max_seq_len:
        raise PipelineError("Fireworks preparation and trainer context limits must match")


class FireworksProvider:
    """Own the Fireworks training and deployment lifecycle."""

    name = "fireworks"

    def model_from_options(self, options: ModelOptions) -> ModelSpec:
        model = resolve_model_options(options, MODEL_SPECS, provider=self.name)
        _validate_model(model)
        return model

    def settings_from_options(self, options: TrainingOptions) -> SFTSettings:
        if any(getattr(options, name) is not None for name in ("aws_config", "aws_engine", "aws_trainer", "aws_max_cases", "aws_lora_targets", "aws_rendering")):
            raise PipelineError("--aws-config/--aws-engine/--aws-trainer/--aws-max-cases/--aws-lora-targets requires --provider sagemaker")
        if any(value is not None for value in (
            options.microbatch_token_budget, options.max_spend_usd, options.hourly_rate_usd,
            options.replicas, options.spend_reserve_fraction, options.max_dropped_training_rows
        )):
            raise PipelineError(
                "--max-spend-usd, --hourly-rate-usd, --replicas, and --spend-reserve-fraction are Baseten-only; "
                "--microbatch-token-budget and --max-dropped-training-rows require Baseten or Tinker"
            )
        if options.provisioning_timeout is not None and options.training_mode != "dedicated":
            raise PipelineError("--provisioning-timeout requires --training-mode dedicated")
        if options.sampler_checkpoints == "best":
            raise PipelineError("Fireworks saves sampler weights at every validation; omit --sampler-checkpoints or pass all")
        defaults = SFTSettings()
        settings = SFTSettings(
            max_epochs=options.max_epochs,
            early_stopping_patience=options.early_stopping_patience,
            early_stopping_min_delta=options.early_stopping_min_delta,
            learning_rate=options.learning_rate,
            batch_size=options.batch_size,
            validation_every_steps=options.validation_every_steps,
            seed=options.seed,
            lora_rank=options.lora_rank,
            training_mode=options.training_mode or defaults.training_mode,
            training_shape=options.training_shape,
            provisioning_timeout=defaults.provisioning_timeout if options.provisioning_timeout is None else options.provisioning_timeout,
            lora_alpha=defaults.lora_alpha if options.lora_alpha is None else options.lora_alpha,
            pipeline_depth=defaults.pipeline_depth if options.pipeline_depth is None else options.pipeline_depth,
        )
        settings.validate()
        return settings

    def prepare(
        self,
        workspace_id: str,
        dataset_id: str,
        data_dir: Path,
        *,
        model_options: ModelOptions,
        inference_contract: InferenceContract | None = None,
        source_workspace_id: str | None = None,
        split_from: Path | None = None,
        reasoning_policy: ReasoningPolicy = "omit",
        validation_fraction: float | None = None,
        test_fraction: float | None = None,
        fetch: bool = True,
        check_render: bool = True,
        sync_splits: bool = True,
    ) -> dict[str, Any]:
        model = resolve_rendering_model(preflight_model(self.model_from_options(model_options)))
        return prepare_dataset(
            workspace_id,
            dataset_id,
            model,
            data_dir,
            inference_contract=inference_contract,
            source_workspace_id=source_workspace_id,
            split_from=split_from,
            reasoning_policy=reasoning_policy,
            validation_fraction=(
                DEFAULT_VALIDATION_FRACTION if validation_fraction is None else validation_fraction
            ),
            test_fraction=DEFAULT_TEST_FRACTION if test_fraction is None else test_fraction,
            fetch=fetch,
            check_render=check_render,
            sync_splits=sync_splits,
        )

    def plan(
        self,
        data_dir: Path,
        run_id: str,
        settings: SFTSettings,
        *, replay: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        settings.validate()
        manifest = _load_json(data_dir / "prepared" / "manifest.json")
        if not isinstance(manifest, dict):
            raise PipelineError("prepared manifest is not an object")
        from smithtune.dataset import require_current_preparation
        require_current_preparation(manifest)
        split = _prepared_split(manifest)
        for partition in ("train", "validation"):
            if split[partition] < 1:
                raise PipelineError(f"prepared dataset has no {partition} rows")
        source = manifest.get("langsmith")
        if not isinstance(source, dict):
            raise PipelineError("prepared manifest has no LangSmith source summary")
        model = resolve_prepared_model(manifest, MODEL_SPECS, provider="fireworks", allow_legacy=True)
        _validate_model(model)
        lora_rank = settings.lora_rank or model.default_lora_rank
        from smithtune.providers.validation import training_schedule

        value = {
            "run_id": run_id,
            "method": "Fireworks Training API serverless LoRA SFT",
            "training_api": TRAINING_BASE_URL,
            "execution": {"requires_active_client": True},
            "base_model": model.base_model,
            "source_examples_sha256": manifest.get("source_examples_sha256"),
            "dataset": {
                "source_rows": source.get("examples"),
                "train_rows": split["train"],
                "validation_rows": split["validation"],
                "test_rows": split["test"],
            },
            "cookbook": {
                "commit": COOKBOOK_COMMIT,
                "recipe": "smithtune.providers.fireworks.training (uses the pinned SFT runtime helpers)",
            },
            "config": {
                "tokenizer_model": model.tokenizer_model,
                "tokenizer_revision": model.tokenizer_revision,
                "renderer": model.renderer,
                "thinking_trace_history_mode": model.thinking_trace_history_mode,
                "reasoning_effort": model.reasoning_effort,
                "loss_target": "each assistant target once, with zero loss on history",
                "max_seq_len": model.max_seq_len,
                "lora_rank": lora_rank,
                "lora_alpha": settings.lora_alpha,
                "learning_rate": settings.learning_rate,
                "max_epochs": settings.max_epochs,
                "early_stopping_patience": settings.early_stopping_patience,
                "early_stopping_min_delta": settings.early_stopping_min_delta,
                "batch_size": settings.batch_size,
                "validation_every_steps": settings.validation_every_steps,
                "pipeline_depth": settings.pipeline_depth,
                "seed": settings.seed,
                "group_by_length": True,
                "adam_beta2": 0.95,
                "weight_decay": 0.01,
                "warmup_steps": 0,
            },
            "training_schedule": {
                **training_schedule(split["train"], settings.batch_size,
                                    settings.max_epochs, settings.validation_every_steps),
                "training_units": split["train"],
                "training_unit": "trajectories",
                "estimate": False,
            },
            "evaluation": "cross-entropy loss and perplexity on validation after each epoch; test is reserved for replay",
            "checkpoint": "each validation saves resumable and promotable checkpoints; the lowest-loss validation is selected",
            "cost": "serverless token charges at the current account rate; resolve in the Fireworks console before confirmation",
            "deployment": "not included in training; a promoted LoRA needs a separately confirmed on-demand deployment",
        }
        if settings.validation_every_steps is not None:
            value["evaluation"] = (f"cross-entropy loss and perplexity on validation every {settings.validation_every_steps} optimizer steps "
                                   "and at each epoch end, without duplicate checks; test is reserved for replay")
        if settings.training_mode == "dedicated":
            from smithtune.providers.fireworks.dedicated import resolve_shape

            value.update(
                training_mode="dedicated",
                method="Fireworks Training API dedicated LoRA SFT",
                training_api=FIREWORKS_BASE_URL,
                dedicated=resolve_shape(model, lora_rank, settings.training_shape,
                                        timeout=settings.provisioning_timeout, replay=replay is not None),
                cost="dedicated trainer time charges until cleanup; account access and available capacity required",
                deployment="trainer deleted on exit; checkpoints remain subject to Fireworks retention; promotion and permanent serving are separate",
            )
        if replay is not None:
            from smithtune.evaluation.replay import preview_replay_for_plan

            preview = preview_replay_for_plan(data_dir, replay)
            value["replay"] = {**preview, "serving_mode": settings.training_mode, "evaluated_models": 2}
            if settings.training_mode == "dedicated":
                value["replay"]["cost"] = "separate temporary base and tuned inference deployments, time-billed in addition to the trainer until cleanup"
        return value

    def train(
        self, data_dir: Path, run_dir: Path, run_id: str, settings: SFTSettings,
        *, confirm: bool, init_from_checkpoint: str | None,
        replay: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        _require_confirm(confirm, "training and replay" if replay is not None else "training")
        if run_dir.exists() and any(run_dir.iterdir()):
            raise PipelineError(f"run directory must be new or empty: {run_dir}")
        if settings.training_mode == "dedicated" and init_from_checkpoint is not None:
            from smithtune.providers.fireworks.dedicated import checkpoint_parts

            checkpoint_parts(init_from_checkpoint)
        plan = self.plan(data_dir, run_id, settings, replay=replay)
        if not os.environ.get("FIREWORKS_API_KEY"):
            raise PipelineError("FIREWORKS_API_KEY is not set")
        if replay is not None:
            from smithtune.evaluation.replay import validate_judge_credentials

            # Check before writing the run directory so a missing key can be fixed and retried.
            validate_judge_credentials(replay["judge_model"])
        model = _model_from_manifest(_load_json(data_dir / "prepared" / "manifest.json"))
        if settings.training_mode == "serverless":
            preflight_model(model)
        load_training_renderer(model)
        from training.recipes import sft_loop
        from training.utils import RunnerConfig, WandBConfig
        from smithtune.providers.fireworks.training import ServerlessTraining

        run_dir.mkdir(parents=True, exist_ok=True)
        _set_skill_session()
        os.environ["FIREWORKS_BASE_URL"] = FIREWORKS_BASE_URL
        _json_dump(run_dir / "plan.json", plan)
        if replay is not None:
            from smithtune.evaluation.replay import ensure_judge_calibration, prepare_replay_evaluation, preflight_langsmith
            from smithtune.inference import _chat_completion

            preflight_langsmith(data_dir)
            prepare_replay_evaluation(
                data_dir, run_dir / "replay", replay["max_points_per_trajectory"], replay["max_output_tokens"],
            )
            ensure_judge_calibration(_load_jsonl(run_dir / "replay" / "cases.jsonl"),
                                     run_dir / "replay", replay["judge_model"], _chat_completion)
        cfg = sft_loop.Config(
            log_path=str(run_dir), base_model=model.base_model,
            dataset=str(data_dir / "prepared" / "train.jsonl"),
            evaluation_dataset=str(data_dir / "prepared" / "validation.jsonl"),
            tokenizer_model=model.tokenizer_model, tokenizer_revision=model.tokenizer_revision,
            tokenizer_trust_remote_code=model.trust_remote_code, renderer_name=model.renderer,
            thinking_trace_history_mode=model.thinking_trace_history_mode,
            train_on_what=SFT_TARGET_POLICY, serverless=settings.training_mode == "serverless",
            lora_rank=settings.lora_rank or model.default_lora_rank, lora_alpha=settings.lora_alpha,
            max_seq_len=model.max_seq_len, learning_rate=settings.learning_rate,
            epochs=settings.max_epochs, batch_size=settings.batch_size,
            pipeline_depth=settings.pipeline_depth, seed=settings.seed, group_by_length=True,
            init_from_checkpoint=init_from_checkpoint, wandb=WandBConfig(project=None),
            runner=RunnerConfig(status_file=str(run_dir / "status.json"),
                                metadata_file=str(run_dir / "metadata.json"),
                                metrics_file=str(run_dir / "metrics.jsonl")),
        )
        _write_run_md(run_dir / "run.md", plan, "job_running", "wait for training and replay")
        result = None
        try:
            session_class = ServerlessTraining
            session_options = {}
            if settings.validation_every_steps is not None:
                session_options["validation_every_steps"] = settings.validation_every_steps
            if settings.training_mode == "dedicated":
                from smithtune.providers.fireworks.dedicated import DedicatedTraining

                session_class = DedicatedTraining
                session_options["dedicated"] = plan["dedicated"]
            with session_class(cfg, run_dir, reasoning_effort=model.reasoning_effort, **session_options) as session:
                result = run_early_stopping(settings, session.run_epoch, init_from_checkpoint)
                _json_dump(run_dir / "epochs.json", result["epochs"])
                _json_dump(run_dir / "result.json", result)
                session.complete()
                if replay is not None:
                    from smithtune.evaluation.replay import run_replay_evaluation, training_metadata
                    from smithtune.providers.fireworks.sampling import FireworksReplaySampler

                    checkpoint = result["best"]["resume_checkpoint"]
                    sampler_class = FireworksReplaySampler
                    sampler_options = {}
                    if settings.training_mode == "dedicated":
                        from smithtune.providers.fireworks.dedicated import DedicatedReplaySampler

                        sampler_class = DedicatedReplaySampler
                        sampler_options["dedicated"] = plan["dedicated"]
                    sampler = sampler_class(
                        model, checkpoint, run_dir / "replay", service=session.service,
                        snapshot=session.snapshot(checkpoint),
                        lora_rank=cfg.lora_rank, lora_alpha=cfg.lora_alpha, **sampler_options,
                    )
                    _write_run_md(run_dir / "run.md", plan, "evaluating", "wait for replay")
                    result["replay"] = run_replay_evaluation(
                        data_dir, run_dir / "replay", checkpoint,
                        base_model=model.base_model, replay_sampler=sampler, confirm=True,
                        training=training_metadata(run_dir), **replay,
                    )
                    _json_dump(run_dir / "result.json", result)
        except BaseException:
            phase = "replay_incomplete" if result is not None else "failed"
            _write_run_md(run_dir / "run.md", plan, phase,
                          "training completed; inspect replay results" if result is not None else "inspect status.json and metrics.jsonl")
            raise
        _write_run_md(run_dir / "run.md", plan, "training_completed", "inspect replay/summary.json" if replay is not None else "run evaluate --run-dir")
        return result

    def promote(self, run_dir: Path, output_model_id: str, *, confirm: bool, account_id: str | None = None) -> None:
        _require_confirm(confirm, "checkpoint promotion")
        _validate_resource_id(output_model_id, "output model id")
        if not os.environ.get("FIREWORKS_API_KEY"):
            raise PipelineError("FIREWORKS_API_KEY is not set")
        result = _load_json(run_dir / "result.json")
        best = result.get("best")
        job_id = best.get("job_id") if isinstance(best, dict) else None
        checkpoint = best.get("promotable_checkpoint") if isinstance(best, dict) else None
        if not isinstance(job_id, str) or not isinstance(checkpoint, str):
            raise PipelineError("run result does not contain a best job and checkpoint")
        plan = _load_json(run_dir / "plan.json")
        base_model = plan.get("base_model")
        if not isinstance(base_model, str):
            raise PipelineError("run plan does not contain a base model")
        if account_id is not None and not checkpoint.startswith(f"accounts/{account_id}/"):
            raise PipelineError("--account-id must match the account owning the selected training checkpoint")
        receipt = run_dir / "promotion.json"
        identity = {"job_id": job_id, "checkpoint": checkpoint, "output_model_id": output_model_id}
        previous = []
        if receipt.exists():
            saved = _load_json(receipt)
            # Keep earlier names when registering another model from this run.
            previous = [{key: value for key, value in saved.items() if key != "previous_promotions"},
                        *saved.get("previous_promotions", [])]
            for promoted in previous:
                if promoted.get("output_model_id") != output_model_id:
                    continue
                if any(promoted.get(key) != value for key, value in identity.items()) or promoted.get("base_model", base_model) != base_model:
                    raise PipelineError("saved promotion does not match the selected checkpoint or base model; choose a new --output-model-id")
                return
        _set_skill_session(run_dir)
        os.environ["FIREWORKS_BASE_URL"] = FIREWORKS_BASE_URL
        from fireworks.training.sdk import FireworksClient

        client = FireworksClient(
            api_key=os.environ["FIREWORKS_API_KEY"],
            base_url=FIREWORKS_BASE_URL,
            additional_headers={
                "X-Fireworks-Client-Source": CLIENT_SOURCE,
                "X-Fireworks-Session-Id": os.environ["FIREWORKS_SESSION_ID"],
            },
        )
        try:
            if plan.get("training_mode") == "dedicated":
                client.promote_checkpoint(name=checkpoint, output_model_id=output_model_id, base_model=base_model)
            else:
                client.promote_session_checkpoint(checkpoint, output_model_id, base_model)
        finally:
            client.close()
        _json_dump(
            receipt,
            {"promoted_at_utc": _utc_now(), **identity, "base_model": base_model,
             **({"previous_promotions": previous} if previous else {})},
        )

    def deploy(
        self,
        run_dir: Path,
        account_id: str,
        output_model_id: str,
        deployment_id: str,
        deployment_shape: str | None = None,
        *,
        confirm: bool,
        timeout: float = DEPLOYMENT_TIMEOUT_SECONDS,
    ) -> dict[str, Any]:
        _validate_resource_id(account_id, "account id")
        _validate_resource_id(output_model_id, "output model id")
        _validate_resource_id(deployment_id, "deployment id")
        if deployment_shape is not None and not deployment_shape.strip():
            raise PipelineError("--deployment-shape must not be empty")
        if not math.isfinite(timeout) or not 1 <= timeout <= 7200:
            raise PipelineError("deployment timeout must be between 1 and 7200 seconds")
        model = f"accounts/{account_id}/models/{output_model_id}"
        deployment = f"accounts/{account_id}/deployments/{deployment_id}"
        if not confirm:
            return self._deploy_preview(run_dir, account_id, model, deployment, output_model_id, deployment_shape)
        if not os.environ.get("FIREWORKS_API_KEY"):
            raise PipelineError("FIREWORKS_API_KEY is not set")
        if deployment_shape is None:
            _require_shape_matching()
        self.promote(run_dir, output_model_id, confirm=confirm, account_id=account_id)
        _set_skill_session(run_dir)
        # Match after promotion: the promoted model must exist before Fireworks can match its shapes.
        shape = {"name": deployment_shape, "source": "explicit"} if deployment_shape else _match_deployment_shape(model, account_id)
        print(f"Deployment shape: {_describe_shape(shape)}", file=sys.stderr)
        print("Creating the Fireworks deployment; this can take several minutes...", file=sys.stderr)
        handoff = ["smithtune", "deploy", "--provider", "fireworks", "--run-dir", str(run_dir), "--account-id", account_id,
                   "--output-model-id", output_model_id, "--deployment-id", deployment_id,
                   "--deployment-shape", shape["name"], "--confirm"]
        model_route = f"{model}#{deployment}"
        endpoint = {"inference_url": INFERENCE_URL, "model": model_route, "deployment": deployment,
                    "deployment_shape": shape, "smoke_test": {"status": "pending"}}
        receipt = run_dir / "endpoint.json"
        deadline = time.monotonic() + timeout
        try:
            _run_firectl_change(
                ["firectl", "deployment", "create", model, "--deployment-id", deployment_id,
                 "--deployment-shape", shape["name"], "--account-id", account_id],
                "create the deployment", handoff, agent_safe_allowed=True, timeout=timeout,
            )
        except subprocess.TimeoutExpired:
            endpoint["creation_status"] = "unknown"
            _json_dump(receipt, endpoint)
            raise PipelineError(
                f"Fireworks deployment creation timed out after {int(timeout)}s; its outcome is unknown. "
                f"Inspect {deployment} before retrying. If it exists, stop it with smithtune undeploy "
                f"--provider fireworks --account-id {account_id} --deployment-id {deployment_id} --confirm"
            ) from None
        _json_dump(receipt, endpoint)
        # READY can still be waiting for capacity; serve only once a replica is ready.
        _wait_for_ready_replica(deployment, account_id, timeout, deadline=deadline)
        try:
            endpoint["smoke_test"] = _inference_smoke_test(model_route)
        except Exception:
            endpoint["smoke_test"] = {"status": "failed"}
            _json_dump(receipt, endpoint)
            raise
        _json_dump(receipt, endpoint)
        return endpoint

    def _deploy_preview(self, run_dir: Path, account_id: str, model: str, deployment: str, output_model_id: str,
                        deployment_shape: str | None) -> dict[str, Any]:
        promoted = _saved_promotion(run_dir, output_model_id)
        if deployment_shape:
            shape: dict[str, Any] = {"name": deployment_shape, "source": "explicit"}
        elif promoted:
            _require_shape_matching()
            shape = _match_deployment_shape(model, account_id)
        else:
            shape = {"source": "matched_after_promotion",
                     "note": "the checkpoint is promoted first, then its validated deployment shapes are matched"}
        return {"status": "preview", "model": model, "deployment": deployment,
                "promotion": "saved" if promoted else "pending", "deployment_shape": shape,
                "next_command": "rerun with --confirm to promote, create the deployment, and smoke test it"}

    def undeploy(self, account_id: str, deployment_id: str, *, confirm: bool) -> None:
        _require_confirm(confirm, "deployment deletion")
        _validate_resource_id(deployment_id, "deployment id")
        handoff = ["smithtune", "undeploy", "--provider", "fireworks", "--account-id", account_id,
                   "--deployment-id", deployment_id, "--confirm"]
        _run_firectl_change(
            ["firectl", "deployment", "delete", f"accounts/{account_id}/deployments/{deployment_id}",
             "--account-id", account_id, "--ignore-checks", "--wait"],
            "delete the deployment", handoff, agent_safe_allowed=False,
        )


def _run_firectl_change(command: list[str], action: str, handoff: list[str], *, agent_safe_allowed: bool,
                       timeout: float | None = None) -> None:
    """Run a mutating firectl command; hand it to the user when firectl refuses agents."""
    try:
        result = _run(command, capture=True, timeout=timeout)
    except subprocess.CalledProcessError as exc:
        output = f"{exc.stdout or ''}\n{exc.stderr or ''}"
        if "cannot run inside an AI agent" in output:
            account = command[command.index("--account-id") + 1]
            # firectl allows some changes on accounts listed in FIRECTL_AGENT_SAFE_ACCOUNTS; deletes never.
            option = (f" If your team allows agents to change this account, set FIRECTL_AGENT_SAFE_ACCOUNTS={account} instead."
                      if agent_safe_allowed else " firectl never lets agents do this, even on agent-safe accounts.")
            raise PipelineError(
                f"Fireworks blocks firectl from changing resources inside an AI agent, so smithtune cannot {action} here. "
                f"Run this yourself in a terminal outside the agent: {shlex.join(handoff)}.{option}"
            ) from None
        if "code = AlreadyExists" in output:
            raise PipelineError(
                f"cannot {action}: it already exists in Fireworks. Choose a new --deployment-id, "
                "or stop the existing one with smithtune undeploy first"
            ) from None
        detail = next((line.strip() for line in output.splitlines() if "fail" in line.lower() or "error" in line.lower()), "")
        raise PipelineError(f"firectl could not {action}" + (f": {detail[:300]}" if detail else "")) from None
    for line in (result.stdout or "").splitlines()[-3:]:
        print(line, file=sys.stderr)


def _require_shape_matching() -> None:
    installed = firectl_version()
    if installed is None or installed < MIN_FIRECTL_SHAPE_MATCH:
        found = ".".join(map(str, installed)) if installed else "unknown"
        raise PipelineError(
            f"automatic deployment shape selection needs firectl {'.'.join(map(str, MIN_FIRECTL_SHAPE_MATCH))} or newer "
            f"(found {found}); run `firectl upgrade`, or pass --deployment-shape"
        )


def _match_deployment_shape(model: str, account_id: str) -> dict[str, Any]:
    """Use the first validated shape the server matches for this account (its preference order)."""
    try:
        result = _run(["firectl", "deployment-shape-version", "match", "--account-id", account_id,
                       "--model", model, "-o", "json"], capture=True)
        shapes = json.loads(result.stdout)
    except subprocess.CalledProcessError as exc:
        raise PipelineError(f"firectl could not match a deployment shape for {model}; pass --deployment-shape") from exc
    except ValueError as exc:
        raise PipelineError("firectl returned invalid deployment shape JSON; pass --deployment-shape") from exc
    if not isinstance(shapes, list):
        raise PipelineError("firectl returned invalid deployment shape JSON; pass --deployment-shape")
    validated = [shape for shape in shapes if isinstance(shape, dict) and shape.get("validated") is True
                 and shape.get("latest_validated") is True and isinstance(shape.get("snapshot"), dict)
                 and isinstance(shape["snapshot"].get("name"), str)]
    if not validated:
        raise PipelineError(f"no validated deployment shape is available to this account for {model}; pass --deployment-shape")
    chosen = validated[0]["snapshot"]
    return {"name": chosen["name"], "version": validated[0].get("name"), "display_name": chosen.get("display_name"),
            "accelerator": f"{chosen.get('accelerator_count')}x {chosen.get('accelerator_type')}", "source": "matched",
            "alternatives": [shape["snapshot"].get("display_name") for shape in validated[1:]]}


def _describe_shape(shape: dict[str, Any]) -> str:
    if shape["source"] == "explicit":
        return f"{shape['name']} (from --deployment-shape)"
    return f"{shape.get('display_name') or shape['name']} ({shape.get('accelerator')}; matched by firectl)"


def _saved_promotion(run_dir: Path, output_model_id: str) -> bool:
    receipt = run_dir / "promotion.json"
    if not receipt.exists():
        return False
    saved = _load_json(receipt)
    promotions = [saved, *saved.get("previous_promotions", [])] if isinstance(saved, dict) else []
    return any(isinstance(item, dict) and item.get("output_model_id") == output_model_id for item in promotions)


def _wait_for_ready_replica(deployment: str, account_id: str, timeout: float, *, deadline: float) -> None:
    while True:
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            break
        try:
            result = _run(["firectl", "deployment", "get", deployment, "--account-id", account_id, "-o", "json"],
                          capture=True, timeout=remaining)
        except subprocess.TimeoutExpired:
            break
        try:
            state = json.loads(result.stdout)
        except ValueError as exc:
            raise PipelineError("firectl returned invalid deployment JSON") from exc
        ready = (state.get("replica_stats") or {}).get("ready_replica_count") or 0
        if state.get("state") in {"FAILED", "DELETING", "DELETED"}:
            raise PipelineError(f"Fireworks deployment is {state.get('state')}; inspect it in Fireworks")
        if time.monotonic() >= deadline:
            break
        if ready > 0:
            return
        print(f"Waiting for a ready replica (state {state.get('state')}, ready replicas {ready})...", file=sys.stderr)
        time.sleep(min(READY_POLL_SECONDS, max(0, deadline - time.monotonic())))
    raise PipelineError(
        f"Fireworks deployment {deployment} has no ready replica confirmed within {int(timeout)}s of creation "
        "(capacity may be pending); stop it with smithtune undeploy "
        f"--provider fireworks --account-id {account_id} --deployment-id {deployment.rsplit('/', 1)[1]} --confirm"
    )


def _validate_resource_id(value: str, label: str) -> None:
    if not RESOURCE_ID.fullmatch(value):
        raise PipelineError(f"{label} must use 1-63 lowercase letters, digits, or hyphens")


def _inference_smoke_test(model_route: str) -> dict[str, Any]:
    payload = json.dumps(
        {
            "model": model_route,
            "messages": [{"role": "user", "content": "Reply with the single word ready."}],
            "temperature": 0,
            "max_tokens": 512,
        }
    ).encode()
    request = urllib.request.Request(
        INFERENCE_URL,
        data=payload,
        method="POST",
        headers={
            "Authorization": f"Bearer {os.environ['FIREWORKS_API_KEY']}",
            "Content-Type": "application/json",
            "X-Fireworks-Client-Source": CLIENT_SOURCE,
            "X-Fireworks-Session-Id": os.environ["FIREWORKS_SESSION_ID"],
        },
    )
    try:
        with open_without_redirects(request, timeout=180) as response:
            body = json.load(response)
    except urllib.error.HTTPError as exc:
        raise PipelineError(f"inference smoke test failed with HTTP {exc.code}") from exc
    choices = body.get("choices", [])
    if not choices:
        raise PipelineError("inference smoke test returned no choices")
    return {"http_status": 200, "finish_reason": choices[0].get("finish_reason")}
