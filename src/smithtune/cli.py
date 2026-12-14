#!/usr/bin/env python3
"""Fine-tune models on LangSmith trajectories with Fireworks, Baseten, or Tinker, then compare base and tuned models in LangSmith."""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import tempfile
import uuid
from contextlib import ExitStack, contextmanager
from dataclasses import fields
from datetime import UTC, datetime
from pathlib import Path

from smithtune import controller, data_rights, dataset, dataset_workflow
from smithtune.evaluation import replay as replay_evaluation
from smithtune.evaluation import langsmith as reporting
from smithtune.inference_contract import ContractError, load_inference_contract
from smithtune.inference import BasetenEndpoint
from smithtune.providers.baseten.provider import (
    MODEL_SPECS as BASETEN_MODEL_SPECS,
    BasetenRuntimeError,
    BasetenSFTSettings,
)
from smithtune.providers.fireworks.provider import (
    MODEL_SPECS as FIREWORKS_MODEL_SPECS,
    FireworksProvider,
    SFTSettings as FireworksSFTSettings,
)
from smithtune.providers.sagemaker import MODEL_SPECS as SAGEMAKER_MODEL_SPECS, SageMakerProvider
from smithtune.training.engines import resolve_recipe
from smithtune.providers.tinker.provider import MODEL_SPECS as TINKER_MODEL_SPECS, TinkerRuntimeError
from smithtune.providers.base import CommonSFTSettings, ModelOptions, PipelineError, TrainingOptions
from smithtune.providers import PROVIDERS, get_provider
from smithtune.providers.baseten import CAPACITY as BASETEN_CAPACITY, deployment as baseten_deployment, require_api_key as require_baseten_key
from smithtune.rendering import DEFAULT_REPLAY_MAX_TOKENS
from smithtune import get_version
from smithtune.doctor import diagnose
from smithtune.artifacts import _json_dump, _load_json, output_lock
from smithtune.progress import command_status


JUDGE_MODEL_HELP = ("evaluation judge (default: %(default)s); baseten/<model-id>, anthropic/<model-id>, "
                    "or a Fireworks model ID such as accounts/fireworks/models/deepseek-v4p1-flash")


def _add_replay_options(command):
    command.add_argument("--judge-model", default=replay_evaluation.DEFAULT_JUDGE_MODEL, help=JUDGE_MODEL_HELP)
    command.add_argument("--concurrency", type=int, default=replay_evaluation.DEFAULT_EVALUATION_CONCURRENCY,
                         help="concurrent evaluation cases (default: %(default)s)")
    command.add_argument("--max-points-per-trajectory", type=int, help="optional replay cap; default scores every assistant action")
    command.add_argument("--max-output-tokens", type=int, default=DEFAULT_REPLAY_MAX_TOKENS,
                         help="maximum generated response tokens (default: %(default)s)")


def _training_replay(args):
    values = {key: getattr(args, key) for key in (
        "judge_model", "concurrency", "max_points_per_trajectory", "max_output_tokens",
    )}
    if not args.evaluate:
        defaults = {"judge_model": replay_evaluation.DEFAULT_JUDGE_MODEL,
                    "concurrency": replay_evaluation.DEFAULT_EVALUATION_CONCURRENCY,
                    "max_points_per_trajectory": None, "max_output_tokens": DEFAULT_REPLAY_MAX_TOKENS}
        if values != defaults:
            raise PipelineError("replay options require --evaluate")
        return {}
    return {"replay": values}


def _parser() -> argparse.ArgumentParser:
    project = Path.cwd()
    parser = argparse.ArgumentParser(
        prog="smithtune", description=__doc__,
        epilog=f"Data Rights and Permitted Use: {data_rights.DOCUMENT_URL}",
    )
    parser.add_argument("--version", action="version", version=f"%(prog)s {get_version()}")
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("doctor", help="report installed dependencies and configuration without network calls")
    sub.add_parser(
        "acknowledge-data-rights", help="acknowledge reading Data Rights and Permitted Use",
        description=f"Read {data_rights.DOCUMENT_URL}, then acknowledge in an interactive terminal. No network calls are made.",
    )

    models = sub.add_parser("models", help="show supported training models")
    models_sub = models.add_subparsers(dest="models_command", metavar="{list}", required=True)
    models_list = models_sub.add_parser(
        "list", help="list smithtune's supported models without network calls",
        description="List smithtune's supported training models as JSON. No credentials or downloads are needed; live provider availability is checked during prepare and train.",
    )
    models_list.add_argument(
        "--provider", choices=tuple(PROVIDERS), help="filter by provider (default: all providers)",
    )

    curate = sub.add_parser("dataset", help="curate trajectories from a tracing project")
    curate_sub = curate.add_subparsers(dest="dataset_command", metavar="{pull,triage,push,resume,publish-splits}", required=True)
    for name, help_text in {
        "pull": "download trajectories and their per-turn tools to a saved directory",
        "triage": "review trajectory quality with an agent council against --rubric or --rule criteria; preview before --confirm",
        "push": "preview a dataset upload; --confirm uploads",
        "resume": "show pending stages; --confirm continues saved work",
    }.items():
        command = curate_sub.add_parser(name, help=help_text, description=help_text)
        command.add_argument("directory", nargs="?", type=Path,
                             help="download directory (generated if omitted)" if name == "pull" else "saved directory from dataset pull")
        if name == "pull":
            command.add_argument("--workspace-id", help="LangSmith workspace containing the tracing project")
            command.add_argument("--project-id", help="LangSmith tracing project to pull root runs from")
            command.add_argument("--start-time", help="inclusive root start time (default: 24 hours before end)")
            command.add_argument("--end-time", help="exclusive root start time (default: now)")
            command.add_argument("--filter", help="LangSmith root-run filter; matching roots select full threads, including runs outside the filter/time window")
            command.add_argument("--target-count", type=int, help="desired council-approved trajectories, or structurally usable trajectories with --no-triage (default: 100)")
            command.add_argument("--max-candidates", type=int, help="maximum new candidates per collection round (default: 1000, maximum: 2000)")
            command.add_argument("--supervision-scope", choices=("all-assistant", "skip-initial-history"),
                                 help="assistant loss targets: all-assistant (default), or skip initial input history using trajectory run-ID groups")
            command.add_argument("--no-triage", action="store_true", default=None, help="count structurally usable trajectories toward the target; skip council review (saved for this directory)")
        if name == "push":
            destination = command.add_mutually_exclusive_group()
            destination.add_argument("--name", help="new dataset name; saved for resume")
            destination.add_argument("--dataset-id", help="existing dataset to extend")
        if name == "triage":
            command.add_argument("--judges", help="comma-separated model aliases or provider:model; requests council judging")
            command.add_argument("--rule", action="append", help="criterion requiring council judging; repeat for multiple rules")
            command.add_argument("--rubric", type=Path, help="UTF-8 file with selection criteria; requests council judging and saves the text for resume")
            command.add_argument("--config", type=Path, help=argparse.SUPPRESS)
            command.add_argument("--runner", choices=("api", "deepagent"), help=argparse.SUPPRESS)
            command.add_argument("--max-output-tokens", type=int, help=argparse.SUPPRESS)
            command.add_argument("--attempts", type=int, help=argparse.SUPPRESS)
        if name in {"pull", "triage"}:
            command.add_argument("--concurrency", type=int,
                                 help="concurrent downloads (default: 4, capped at 4)" if name == "pull" else "concurrent judge tasks (default: 4, maximum: 16)")
        if name != "pull":
            command.add_argument("--confirm", action="store_true", help={
                "triage": "run paid council judging; otherwise preview",
                "push": "upload eligible trajectories; otherwise preview",
                "resume": "continue saved pending stages; otherwise show local status",
            }[name])

    publish_splits = curate_sub.add_parser(
        "publish-splits",
        help="publish and verify existing prepared split memberships",
        description="Publish train, validation, and test memberships from existing prepared artifacts without fetching, converting, rendering, or splitting the dataset again.",
    )
    publish_splits.add_argument(
        "--data-dir", type=Path, required=True,
        help="existing prepared dataset directory containing raw/ and prepared/ artifacts",
    )

    prep = sub.add_parser("prepare", help="fetch, convert, split, and validate all trajectories")
    prep.add_argument("--provider", choices=tuple(PROVIDERS), default="fireworks", help="training provider (default: %(default)s)")
    prep.add_argument("--data-dir", type=Path, default=project / "data", help="dataset directory (default: ./data in the current working directory)")
    prep.add_argument("--workspace-id", required=True)
    prep.add_argument("--dataset-id", required=True)
    prep.add_argument("--source-workspace-id", help="default workspace for automatic source tool capture; example metadata.source_workspace_id takes precedence (default: dataset workspace)")
    prep.add_argument("--inference-contract", type=Path, help="explicit global tool-schema override; default uses recorded per-assistant tool availability")
    prep.add_argument(
        "--reasoning-policy", choices=["omit", "preserve"], default="omit",
        help="omit source reasoning from SFT and replay (default), or explicitly preserve readable reasoning",
    )
    prep.add_argument(
        "--reasoning-effort", choices=["low", "high", "max"],
        help="Fireworks GLM-5.3-Flash thinking effort (default: max); saved for training and replay, separate from source --reasoning-policy",
    )
    prep.add_argument(
        "--validation-fraction", type=float,
        help=f"validation fraction for any provider (default: {dataset.DEFAULT_VALIDATION_FRACTION})",
    )
    prep.add_argument(
        "--test-fraction", type=float,
        help=f"test fraction for any provider (default: {dataset.DEFAULT_TEST_FRACTION}; use 0 for no test split)",
    )
    prep.add_argument("--split-from", type=Path, help="reuse split assignments from a previous data directory")
    prep.add_argument("--model", required=True, help="provider model ID or supported model alias")
    prep.add_argument("--max-seq-len", type=int, help="lower the selected model's preparation and training context limit")
    prep.add_argument("--no-fetch", action="store_true", help="reuse the raw export and cached tool schemas; split synchronization still contacts LangSmith")
    prep.add_argument("--no-sync-splits", action="store_true", help="prepare locally without publishing LangSmith dataset splits")
    prep.add_argument("--skip-render-check", action="store_true", help=argparse.SUPPRESS)

    plan = sub.add_parser("plan", help="print the resolved training plan without provisioning resources")
    plan.add_argument(
        "--provider", choices=tuple(PROVIDERS), default="fireworks",
        help="training provider (default: %(default)s)",
    )
    plan.add_argument("--data-dir", type=Path, default=project / "data", help="dataset directory (default: ./data in the current working directory)")
    plan.add_argument("--run-id", default="langsmith-sft", help="label for this preview (default: %(default)s); not reserved for training")

    training = sub.add_parser("train", help="run paid SFT after plan approval")
    training.add_argument(
        "--provider", choices=tuple(PROVIDERS), default="fireworks",
        help="training provider (default: %(default)s)",
    )
    training.add_argument("--data-dir", type=Path, default=project / "data", help="dataset directory (default: ./data in the current working directory)")
    training.add_argument("--run-dir", type=Path, help="output directory (default: ./runs/<run-id>); must be new or empty")
    training.add_argument("--run-id", help="run name (default: generated from the UTC timestamp and a random suffix)")
    training.add_argument("--init-from-checkpoint")
    training.add_argument("--confirm", action="store_true")
    training.add_argument("--detach", action="store_true", help="run independently of this terminal on the current machine; inspect with status/logs")

    observation = sub.add_parser("status", help="inspect a detached controller on this machine; provider resources are not queried")
    observation.add_argument("--run-dir", type=Path, required=True)
    log = sub.add_parser("logs", help="print a detached controller's log on this machine")
    log.add_argument("--run-dir", type=Path, required=True)
    log.add_argument("--tail", type=int, default=100, help="last N lines (default: %(default)s)")
    log.add_argument("--follow", action="store_true", help="stream until the controller exits; Ctrl-C stops observation only")

    common_defaults = CommonSFTSettings()
    fireworks_defaults = FireworksSFTSettings()
    baseten_defaults = BasetenSFTSettings()
    for command in (plan, training):
        command.add_argument("--evaluate", action="store_true", help="compare base and best checkpoint through provider samplers after training")
        _add_replay_options(command)
        shared = command.add_argument_group(
            "Shared training options", "Supported by every provider.",
        )
        shared.add_argument(
            "--max-epochs", type=int, default=common_defaults.max_epochs,
            help="maximum training epochs (default: %(default)s)",
        )
        shared.add_argument(
            "--early-stopping-patience", type=int, default=common_defaults.early_stopping_patience,
            help="enable early stopping after N epochs without sufficient validation improvement (default: disabled)",
        )
        shared.add_argument(
            "--early-stopping-min-delta", type=float, default=common_defaults.early_stopping_min_delta,
            help="minimum epoch-end validation-loss improvement for patience (default: %(default)s)",
        )
        shared.add_argument(
            "--validation-every-steps", type=int,
            help="validate every N optimizer updates and at epoch end (default: epoch end only)",
        )
        shared.add_argument(
            "--learning-rate", type=float, default=common_defaults.learning_rate,
            help="optimizer learning rate (default: %(default)s)",
        )
        shared.add_argument(
            "--batch-size", type=int, default=common_defaults.batch_size,
            help="training batch size; Baseten and Tinker accumulate microbatches to this effective size (default: %(default)s)",
        )
        shared.add_argument(
            "--seed", type=int, default=common_defaults.seed,
            help="training random seed (default: %(default)s)",
        )
        shared.add_argument(
            "--sampler-checkpoints", choices=("best", "all"),
            help="save sampler weights for each new best (default) or at every validation, so evaluate "
                 "--checkpoint-step can score any validated checkpoint; Fireworks always saves all",
        )
        shared.add_argument(
            "--lora-rank", type=int,
            help="LoRA rank for any provider (default: the prepared model profile's default_lora_rank)",
        )
        fireworks = command.add_argument_group(
            "Fireworks-only options", "Require --provider fireworks; rejected by Baseten and Tinker.",
        )
        fireworks.add_argument(
            "--lora-alpha", type=int,
            help=f"LoRA scaling factor (default: {fireworks_defaults.lora_alpha})",
        )
        fireworks.add_argument(
            "--pipeline-depth", type=int,
            help=f"training pipeline depth (default: {fireworks_defaults.pipeline_depth})",
        )
        fireworks.add_argument(
            "--training-mode", choices=("serverless", "dedicated"),
            help="Fireworks capacity mode (default: serverless)",
        )
        fireworks.add_argument(
            "--training-shape",
            help="dedicated shape resource, optionally versioned (default: automatically select a compatible LoRA shape)",
        )
        fireworks.add_argument(
            "--provisioning-timeout", type=float,
            help="dedicated placement/readiness budget in seconds per stage (default: 1800)",
        )
        microbatched = command.add_argument_group(
            "Baseten and Tinker options", "Require --provider baseten or tinker; rejected by Fireworks.",
        )
        microbatched.add_argument(
            "--microbatch-token-budget", type=int,
            help="token budget per microbatch (default: the prepared model's max_seq_len)",
        )
        microbatched.add_argument(
            "--max-dropped-training-rows", type=int,
            help=f"maximum training rows excluded above the trainer context limit (default: {baseten_defaults.max_dropped_training_rows})",
        )
        baseten = command.add_argument_group(
            "Baseten-only options", "Require --provider baseten; rejected by Fireworks and Tinker.",
        )
        baseten.add_argument(
            "--max-spend-usd", type=float,
            help="active-time spend ceiling in USD; requires --hourly-rate-usd (default: disabled)",
        )
        baseten.add_argument(
            "--hourly-rate-usd", type=float,
            help="total hourly rate in USD for the spend guard; requires --max-spend-usd (default: unset)",
        )
        baseten.add_argument(
            "--replicas", type=int,
            help=f"training replicas (default: {baseten_defaults.replicas})",
        )
        baseten.add_argument(
            "--spend-reserve-fraction", type=float,
            help=f"fraction of spend ceiling reserved for cleanup (default: {baseten_defaults.spend_reserve_fraction})",
        )

    deployment = sub.add_parser("deploy", help="deploy the selected checkpoint and test it; automatically promotes on Fireworks")
    deployment.add_argument("--run-dir", type=Path, required=True)
    deployment.add_argument("--provider", choices=tuple(PROVIDERS), default="fireworks", help="training provider (default: %(default)s)")
    deployment.add_argument("--account-id", help="Fireworks account ID")
    deployment.add_argument("--output-model-id", help="Fireworks model ID")
    deployment.add_argument("--deployment-id", help="Fireworks deployment ID")
    deployment.add_argument("--deployment-shape", help="Fireworks deployment shape (default: matched by firectl after promotion; needs firectl 1.8.5+)")
    deployment.add_argument("--accelerator", help="required Baseten GPU allocation, for example H200:1")
    deployment.add_argument("--max-seq-len", type=int, help="required Baseten evaluation context cap, verified against the live server; does not configure serving context")
    deployment.add_argument("--deployment-timeout", type=float, help="seconds to wait for a ready replica (default: 1800)")
    deployment.add_argument("--confirm", action="store_true")

    eval_plan = sub.add_parser("eval-plan", help="build held-out trajectory replay cases")
    evaluation = sub.add_parser("evaluate", help="compare base and tuned actions with a calibrated judge")
    for command in (eval_plan, evaluation):
        command.add_argument("--provider", choices=tuple(PROVIDERS), default="fireworks", help="candidate serving provider (default: %(default)s)")
        command.add_argument("--run-dir", type=Path, help="training run directory containing the best checkpoint")
        command.add_argument("--data-dir", type=Path, default=project / "data", help="dataset directory (default: ./data in the current working directory)")
        command.add_argument("--output-dir", type=Path, help="replay results directory (default: <run-dir>/replay)")
        command.add_argument(
            "--max-points-per-trajectory",
            type=int,
            default=replay_evaluation.DEFAULT_REPLAY_POINTS,
            help="optional cap; default evaluates every assistant turn",
        )
        command.add_argument("--max-output-tokens", type=int, default=DEFAULT_REPLAY_MAX_TOKENS)
        command.add_argument(
            "--checkpoint-step", type=int,
            help="evaluate the checkpoint saved at this validated optimizer step instead of the best "
                 "(see validations.json; default output: <run-dir>/replay-step-N)",
        )
        serving = command.add_argument_group("Baseten serving options", "Fireworks and Tinker use --run-dir and automatically compare the base model.")
        serving.add_argument("--model-id", help="existing Baseten model ID")
        serving.add_argument("--max-seq-len", type=int, help="existing endpoint's configured context limit (required unless using --run-dir)")
        serving.add_argument("--serving-mode", choices=("sampler", "existing", "temporary"), help="default: sampler; explicit endpoint IDs use existing serving")
        serving.add_argument("--accelerator", help="temporary serving GPU allocation, for example H200:1; omit to reuse saved settings")
        serving.add_argument("--deployment-id", help="existing deployment ID")
        serving.add_argument("--deployment-timeout", type=float, default=600, help="temporary deployment readiness timeout in seconds")
        serving.add_argument("--tuned-model", help="checkpoint name served by the endpoint")
        if command is evaluation:
            serving.add_argument("--base-model", help="optional base-model route served by the same endpoint")
    evaluation.add_argument("--concurrency", type=int, default=replay_evaluation.DEFAULT_EVALUATION_CONCURRENCY)
    evaluation.add_argument("--judge-model", default=replay_evaluation.DEFAULT_JUDGE_MODEL, help=JUDGE_MODEL_HELP)
    evaluation.add_argument("--confirm", action="store_true")

    remove = sub.add_parser("undeploy", help="stop serving capacity for a deployment")
    remove.add_argument("--provider", choices=tuple(PROVIDERS), default="fireworks", help="training provider (default: %(default)s)")
    remove.add_argument("--run-dir", type=Path, help="Baseten run directory containing the deployment receipt")
    remove.add_argument("--account-id", help="Fireworks account ID")
    remove.add_argument("--deployment-id", help="Fireworks deployment ID")
    remove.add_argument("--confirm", action="store_true")
    for command in (plan, training):
        sagemaker_group = command.add_argument_group(
            "SageMaker-only options", "Require --provider sagemaker; rejected by other providers.",
        )
        sagemaker_group.add_argument("--aws-config", type=Path, help="SageMaker job configuration JSON; see docs/aws-training.md")
        sagemaker_group.add_argument("--aws-engine", choices=("auto", "hf-peft"), help="Resolve the model's training engine (default: auto) or require hf-peft")
        sagemaker_group.add_argument("--aws-trainer", choices=("trl", "torch"), help="SageMaker worker backend (default: trl; torch is the reference loop used by parity tests)")
        sagemaker_group.add_argument("--aws-lora-targets", choices=("attention", "all-linear"), help="LoRA modules in the language model: attention query, key, value and output (default) or every decoder-layer linear projection")
        sagemaker_group.add_argument("--aws-rendering", choices=("single-pass", "per-target"), help="SageMaker training examples: single-pass trains a conversation once when its per-target examples are exact prefixes of one another (default); per-target keeps one example per assistant target")
        sagemaker_group.add_argument("--aws-max-cases", type=int, help="guard on replay cases answered inside the job with --evaluate (default: 50)")
    aws = sub.add_parser("aws", help="experimental SageMaker job, artifact and endpoint lifecycle")
    aws_sub = aws.add_subparsers(dest="aws_command", required=True)
    for name in ("status", "stop", "wait", "collect", "evaluate-job", "deploy-plan", "deploy", "endpoint-status", "invoke", "undeploy", "endpoint-smoke"):
        action = aws_sub.add_parser(name)
        action.add_argument("--run-dir", type=Path, required=True)
        if name in {"stop", "wait", "evaluate-job", "deploy", "invoke", "undeploy", "endpoint-smoke"}:
            action.add_argument("--confirm", action="store_true")
        if name in {"deploy-plan", "deploy", "endpoint-smoke"}:
            action.add_argument("--endpoint-config", type=Path, required=True)
            action.add_argument("--endpoint-name", required=True)
        if name in {"wait", "endpoint-status", "undeploy", "endpoint-smoke"}:
            action.add_argument("--timeout", type=float, default=0, help="optional bounded wait in seconds (maximum 3600)")
        if name == "wait":
            action.add_argument("--stop-if-queued", action="store_true", help="stop at timeout if no compute has started; requires --confirm")
        if name in {"invoke", "endpoint-smoke"}:
            action.add_argument("--input", type=Path, required=True, help="JSON messages/tools request; greedy generation")
    return parser


def _aws_command(args):
    from smithtune.providers.sagemaker import deployment as endpoints
    from smithtune.providers.sagemaker.artifacts import collect
    from smithtune.providers.sagemaker.monitoring import wait_for_training
    if args.aws_command in {"status", "stop"}:
        value = SageMakerProvider().status(args.run_dir, stop=args.aws_command == "stop", confirm=getattr(args, "confirm", False))
        if (args.run_dir / "result.json").exists():
            result = _load_json(args.run_dir / "result.json")
            value["training"] = {"status": "complete", "best_epoch": result.get("best_epoch")}
            value["evaluation"] = result.get("evaluation", {"status": "not_requested"})
        return value
    if args.aws_command == "collect":
        return collect(args.run_dir)
    if args.aws_command == "evaluate-job":
        from smithtune.providers.sagemaker.provider import submit_evaluation_job
        return submit_evaluation_job(args.run_dir, confirm=args.confirm)
    if args.aws_command == "wait":
        return wait_for_training(args.run_dir, timeout=args.timeout or 600, stop_if_queued=args.stop_if_queued, confirm=args.confirm)
    if args.aws_command in {"deploy-plan", "deploy", "endpoint-smoke"}:
        settings = endpoints.EndpointSettings.read(args.endpoint_config)
        if args.aws_command == "deploy-plan":
            return endpoints.plan(args.run_dir, settings, args.endpoint_name)
        if args.aws_command == "endpoint-smoke":
            return endpoints.smoke(args.run_dir, settings, args.endpoint_name, _load_json(args.input),
                                   confirm=args.confirm, timeout=args.timeout or 600)
        return endpoints.deploy(args.run_dir, settings, args.endpoint_name, confirm=args.confirm)
    if args.aws_command == "endpoint-status":
        return endpoints.wait(args.run_dir, timeout=args.timeout) if args.timeout else endpoints.status(args.run_dir)
    if args.aws_command == "undeploy":
        if not args.confirm:
            raise PipelineError("endpoint cleanup requires --confirm")
        return endpoints.wait(args.run_dir, timeout=args.timeout, deleting=True) if args.timeout else endpoints.undeploy(args.run_dir, confirm=True)
    if args.aws_command == "invoke":
        if not args.confirm:
            raise PipelineError("endpoint inference requires --confirm")
        return endpoints.invoke(args.run_dir, _load_json(args.input))
    raise PipelineError("unknown AWS command")


def _default_replay_dir(args: argparse.Namespace) -> Path:
    """Keep each evaluated checkpoint's predictions apart from the best checkpoint's."""
    step = getattr(args, "checkpoint_step", None)
    return args.run_dir / ("replay" if step is None else f"replay-step-{step}")


def _model_options(args: argparse.Namespace) -> ModelOptions:
    return ModelOptions(**{field.name: getattr(args, field.name) for field in fields(ModelOptions)})


def _settings_from_args(args: argparse.Namespace) -> CommonSFTSettings:
    options = TrainingOptions(**{
        field.name: getattr(args, field.name) for field in fields(TrainingOptions)
    })
    return get_provider(args.provider).settings_from_options(options)


def _temporary_baseten_plan(args) -> dict | None:
    if args.run_dir is not None and args.run_dir.resolve() == args.output_dir.resolve():
        raise PipelineError("--run-dir and --output-dir must be different directories")
    if args.serving_mode != "temporary":
        if args.accelerator is not None:
            raise PipelineError("--accelerator requires --provider baseten --serving-mode temporary")
        return None
    if args.provider != "baseten":
        raise PipelineError("--serving-mode temporary requires --provider baseten")
    if args.run_dir is None:
        raise PipelineError("Baseten temporary evaluation requires --run-dir")
    if any(value is not None for value in (
        args.model_id, args.deployment_id, args.tuned_model,
    )):
        raise PipelineError("Baseten temporary evaluation uses the training run; omit --model-id, --deployment-id, and --tuned-model")
    if getattr(args, "base_model", None) is not None:
        raise PipelineError("Baseten temporary evaluation does not support --base-model; the generated endpoint serves the checkpoint route")
    if args.command == "evaluate":
        if not args.confirm:
            raise PipelineError("Baseten temporary deployment and evaluation require --confirm")
        if args.concurrency < 1:
            raise PipelineError("evaluation concurrency must be positive")
        if args.max_output_tokens < 1:
            raise PipelineError("--max-output-tokens must be positive")
        require_baseten_key()
        replay_evaluation.validate_judge_credentials(args.judge_model)
    return baseten_deployment.plan(
        args.run_dir, accelerator=args.accelerator, max_seq_len=args.max_seq_len,
        timeout=args.deployment_timeout,
    )


def _run_evaluation(args, endpoint: BasetenEndpoint | None, tuned_model: str, *,
                    unlocked: bool = False, baseten_lifecycle=None, baseten_cleanup=None) -> dict:
    if args.run_dir is not None:
        baseten_deployment.validate_evaluation_model(args.run_dir, args.data_dir)
    run = replay_evaluation.run_replay_evaluation
    if unlocked:
        run = getattr(run, "__wrapped__", run)
    lifecycle_options = {}
    if baseten_lifecycle is not None:
        lifecycle_options = {"baseten_lifecycle": baseten_lifecycle, "baseten_cleanup": baseten_cleanup}
    return run(
        args.data_dir, args.output_dir, tuned_model, args.judge_model,
        base_model=args.base_model, concurrency=args.concurrency,
        max_points_per_trajectory=args.max_points_per_trajectory,
        max_output_tokens=args.max_output_tokens, confirm=args.confirm,
        training=replay_evaluation.training_metadata(args.run_dir),
        baseten_endpoint=endpoint, **lifecycle_options,
    )


def _run_temporary_evaluation(args, temporary_plan: dict) -> dict:
    # Check prepared data without overwriting a saved evaluation before its identity is validated.
    with tempfile.TemporaryDirectory(prefix="smithtune-eval-preflight-") as scratch:
        replay_plan = replay_evaluation.prepare_replay_evaluation(
            args.data_dir, Path(scratch), args.max_points_per_trajectory,
            args.max_output_tokens, baseten_context_limit=temporary_plan["settings"]["max_seq_len"],
        )
    if replay_plan["training_base_model"] != temporary_plan["checkpoint"]["base_model"]:
        raise PipelineError("prepared data base model differs from the Baseten training checkpoint")
    replay_evaluation.preflight_langsmith(args.data_dir)

    def temporary():
        return baseten_deployment.temporary(
            args.run_dir, accelerator=args.accelerator, max_seq_len=args.max_seq_len,
            timeout=args.deployment_timeout, confirm=args.confirm,
        )

    with output_lock(args.output_dir):
        if (args.run_dir / "endpoint.json").exists():
            endpoint, tuned_model = baseten_deployment.load_endpoint(args.run_dir, require_ready=False)
            endpoint = BasetenEndpoint(endpoint.model_id, endpoint.deployment_id, temporary_plan["settings"]["max_seq_len"])

            @contextmanager
            def lifecycle():
                with temporary() as serving:
                    if serving != (endpoint, tuned_model):
                        raise PipelineError("Baseten endpoint identity changed before evaluation")
                    yield tuned_model

            return _run_evaluation(
                args, endpoint, tuned_model, unlocked=True, baseten_lifecycle=lifecycle(),
                baseten_cleanup=lambda: baseten_deployment.undeploy(args.run_dir, confirm=True),
            )
        if any((args.output_dir / name).exists() for name in ("evaluation-config.json", "results.jsonl")):
            raise PipelineError("evaluation output already exists without a saved Baseten endpoint; use a new --output-dir")
        with ExitStack() as serving_stack:
            endpoint, tuned_model = serving_stack.enter_context(temporary())

            @contextmanager
            def lifecycle():
                try:
                    yield tuned_model
                finally:
                    # Release serving before the shared evaluator publishes results.
                    serving_stack.close()

            return _run_evaluation(args, endpoint, tuned_model, unlocked=True,
                                   baseten_lifecycle=lifecycle())


def _run_fireworks_evaluation(args):
    from smithtune.providers.fireworks.sampling import FireworksReplaySampler, checkpoint_from_run

    if args.serving_mode not in (None, "existing", "sampler") or any(value is not None for value in (
        args.model_id, args.deployment_id, args.max_seq_len, args.tuned_model,
        args.accelerator,
    )) or args.deployment_timeout != 600:
        raise PipelineError("Fireworks evaluation uses the saved training mode and --run-dir; omit endpoint and deployment options")
    model = best = None
    if args.run_dir is not None:
        if args.run_dir.resolve() == args.output_dir.resolve():
            raise PipelineError("--run-dir and --output-dir must be different directories")
        model, best = checkpoint_from_run(args.data_dir, args.run_dir, step=args.checkpoint_step)
    if args.command == "eval-plan":
        dataset._require_prepared_provider(_load_json(args.data_dir / "prepared" / "manifest.json"), "fireworks")
        with output_lock(args.output_dir):
            value = replay_evaluation.prepare_replay_evaluation(
                args.data_dir, args.output_dir, args.max_points_per_trajectory, args.max_output_tokens,
            )
            value["serving_mode"] = best.get("training_mode", "serverless") if best else "serverless"
            if best and best.get("dedicated"):
                value["dedicated"] = best["dedicated"]
                value["cost"] = "temporary dedicated trainer plus separate base and tuned inference deployments; time-billed until cleanup"
            if best is not None:
                value["checkpoint"] = best["resume_checkpoint"]
            _json_dump(args.output_dir / "plan.json", value)
            return value
    if best is None:
        raise PipelineError("Fireworks evaluate requires --run-dir containing the saved training result")
    if args.base_model not in (None, model.base_model):
        raise PipelineError("Fireworks replay compares the checkpoint with its own base model")
    if not args.confirm:
        raise PipelineError("model and judge inference require --confirm")
    replay_evaluation.validate_judge_credentials(args.judge_model)
    sampler_class = FireworksReplaySampler
    sampler_options = {}
    if best.get("training_mode") == "dedicated":
        from smithtune.providers.fireworks.dedicated import DedicatedReplaySampler

        sampler_class = DedicatedReplaySampler
        sampler_options["dedicated"] = best["dedicated"]
    sampler = sampler_class(model, best["resume_checkpoint"], args.output_dir,
                            lora_rank=best["lora_rank"], lora_alpha=best["lora_alpha"], **sampler_options)
    return replay_evaluation.run_replay_evaluation(
        args.data_dir, args.output_dir, best["resume_checkpoint"], args.judge_model,
        base_model=model.base_model, concurrency=args.concurrency,
        max_points_per_trajectory=args.max_points_per_trajectory, max_output_tokens=args.max_output_tokens,
        replay_sampler=sampler, confirm=args.confirm,
        training=replay_evaluation.training_metadata(args.run_dir, args.checkpoint_step),
    )


def _run_sagemaker_evaluation(args):
    """Judge and publish the answers a SageMaker job generated; nothing is sampled here."""
    if args.checkpoint_step is not None:
        raise PipelineError("SageMaker replay uses the best exported adapter and does not accept --checkpoint-step")
    from smithtune.providers.sagemaker.sampling import PrecomputedSampler, checkpoint_from_run, require_comparable_adapter

    if args.serving_mode not in (None, "sampler") or any(value is not None for value in (
        args.model_id, args.deployment_id, args.max_seq_len, args.tuned_model, args.accelerator,
    )) or args.deployment_timeout != 600:
        raise PipelineError("SageMaker evaluation uses --run-dir and the answers generated in the job; omit endpoint and deployment options")
    if args.run_dir is None:
        raise PipelineError("SageMaker evaluation requires --run-dir containing the collected training run")
    if args.run_dir.resolve() == args.output_dir.resolve():
        raise PipelineError("--run-dir and --output-dir must be different directories")
    model, checkpoint, artifact_dir, summary = checkpoint_from_run(args.data_dir, args.run_dir)
    if summary["status"] == "not_requested":
        raise PipelineError("this run generated no evaluation answers; train with --evaluate, or run smithtune aws evaluate-job after collecting")
    settings = summary["settings"]
    if args.max_output_tokens not in (DEFAULT_REPLAY_MAX_TOKENS, settings.max_new_tokens):
        raise PipelineError(f"the job generated answers with max_output_tokens={settings.max_new_tokens}; omit or match --max-output-tokens")
    if args.max_points_per_trajectory not in (None, settings.max_points_per_trajectory):
        raise PipelineError(f"the job generated answers with max_points_per_trajectory={settings.max_points_per_trajectory}; omit or match it")
    if args.command == "eval-plan":
        with output_lock(args.output_dir):
            value = replay_evaluation.prepare_replay_evaluation(
                args.data_dir, args.output_dir, settings.max_points_per_trajectory, settings.max_new_tokens,
            )
            value.update(serving_mode="precomputed", evaluated_models=2, checkpoint=checkpoint,
                         evaluation={key: value_ for key, value_ in summary.items() if key != "settings"},
                         cost="no serving resources; judge calls only")
            _json_dump(args.output_dir / "plan.json", value)
            return value
    if summary["status"] != "complete":
        raise PipelineError(
            f"the job's evaluation is {summary['status']} ({summary.get('completed', 0)} of {summary.get('total', '?')} answers); "
            "run smithtune aws evaluate-job --run-dir ... --confirm, then aws wait on the new job and aws collect on this run"
        )
    if args.base_model not in (None, model.base_model):
        raise PipelineError("SageMaker replay compares the adapter with its own base model")
    require_comparable_adapter(artifact_dir)
    if not args.confirm:
        raise PipelineError("judge inference requires --confirm")
    replay_evaluation.validate_judge_credentials(args.judge_model)
    sampler = PrecomputedSampler(model, checkpoint, artifact_dir)
    return replay_evaluation.run_replay_evaluation(
        args.data_dir, args.output_dir, checkpoint, args.judge_model,
        base_model=model.base_model, concurrency=args.concurrency,
        max_points_per_trajectory=settings.max_points_per_trajectory, max_output_tokens=settings.max_new_tokens,
        replay_sampler=sampler, confirm=args.confirm, training=replay_evaluation.training_metadata(args.run_dir),
    )


def _run_baseten_sampler_evaluation(args):
    from smithtune.providers.baseten.sampling import BasetenReplaySampler, checkpoint_from_run

    if any(value is not None for value in (
        args.model_id, args.deployment_id, args.max_seq_len, args.tuned_model,
        args.accelerator,
    )) or args.deployment_timeout != 600:
        raise PipelineError("Baseten sampler replay uses --run-dir; omit endpoint and deployment options")
    dataset._require_prepared_provider(_load_json(args.data_dir / "prepared" / "manifest.json"), "baseten")
    model = checkpoint = None
    if args.run_dir is not None:
        if args.run_dir.resolve() == args.output_dir.resolve():
            raise PipelineError("--run-dir and --output-dir must be different directories")
        model, checkpoint = checkpoint_from_run(args.data_dir, args.run_dir, step=args.checkpoint_step)
    if args.command == "eval-plan":
        with output_lock(args.output_dir):
            value = replay_evaluation.prepare_replay_evaluation(
                args.data_dir, args.output_dir, args.max_points_per_trajectory, args.max_output_tokens,
            )
            value.update(serving_mode="sampler", evaluated_models=2,
                         capacity=BASETEN_CAPACITY, cleanup="deactivate both samplers on exit")
            if checkpoint is not None:
                value["checkpoint"] = checkpoint
            _json_dump(args.output_dir / "plan.json", value)
            return value
    if checkpoint is None:
        raise PipelineError("Baseten sampler evaluation requires --run-dir containing the saved training result")
    if args.base_model not in (None, model.base_model):
        raise PipelineError("sampler replay compares the checkpoint with its own base model")
    if not args.confirm:
        raise PipelineError("sampler compute and judge inference require --confirm")
    replay_evaluation.validate_judge_credentials(args.judge_model)
    sampler = BasetenReplaySampler(model, checkpoint, args.output_dir)
    return replay_evaluation.run_replay_evaluation(
        args.data_dir, args.output_dir, checkpoint, args.judge_model,
        base_model=model.base_model, concurrency=args.concurrency,
        max_points_per_trajectory=args.max_points_per_trajectory, max_output_tokens=args.max_output_tokens,
        replay_sampler=sampler, confirm=args.confirm,
        training=replay_evaluation.training_metadata(args.run_dir, args.checkpoint_step),
    )


def _run_tinker_sampler_evaluation(args):
    from smithtune.providers.tinker import CAPACITY as TINKER_CAPACITY
    from smithtune.providers.tinker.sampling import TinkerReplaySampler, checkpoint_from_run

    if args.serving_mode not in (None, "sampler") or any(value is not None for value in (
        args.model_id, args.deployment_id, args.max_seq_len, args.tuned_model, args.accelerator,
    )) or args.deployment_timeout != 600:
        raise PipelineError("Tinker replay samples the saved checkpoint in --run-dir; omit endpoint and deployment options")
    dataset._require_prepared_provider(_load_json(args.data_dir / "prepared" / "manifest.json"), "tinker")
    model = checkpoint = None
    if args.run_dir is not None:
        if args.run_dir.resolve() == args.output_dir.resolve():
            raise PipelineError("--run-dir and --output-dir must be different directories")
        model, checkpoint = checkpoint_from_run(args.data_dir, args.run_dir, step=args.checkpoint_step)
    if args.command == "eval-plan":
        with output_lock(args.output_dir):
            value = replay_evaluation.prepare_replay_evaluation(
                args.data_dir, args.output_dir, args.max_points_per_trajectory, args.max_output_tokens,
            )
            value.update(serving_mode="sampler", evaluated_models=2, capacity=TINKER_CAPACITY,
                         cleanup="no owned serving resources; closes the sampling session")
            if checkpoint is not None:
                value["checkpoint"] = checkpoint
            _json_dump(args.output_dir / "plan.json", value)
            return value
    if checkpoint is None:
        raise PipelineError("Tinker evaluation requires --run-dir containing the saved training result")
    if args.base_model not in (None, model.base_model):
        raise PipelineError("sampler replay compares the checkpoint with its own base model")
    if not args.confirm:
        raise PipelineError("Tinker sampling and judge inference require --confirm")
    replay_evaluation.validate_judge_credentials(args.judge_model)
    sampler = TinkerReplaySampler(model, checkpoint, args.output_dir)
    return replay_evaluation.run_replay_evaluation(
        args.data_dir, args.output_dir, checkpoint, args.judge_model,
        base_model=model.base_model, concurrency=args.concurrency,
        max_points_per_trajectory=args.max_points_per_trajectory, max_output_tokens=args.max_output_tokens,
        replay_sampler=sampler, confirm=args.confirm,
        training=replay_evaluation.training_metadata(args.run_dir, args.checkpoint_step),
    )


def _eval_baseten_endpoint(args) -> BasetenEndpoint | None:
    if args.provider != "baseten":
        if args.model_id is not None or args.max_seq_len is not None or args.run_dir is not None:
            raise PipelineError("--model-id, --max-seq-len, and --run-dir require --provider baseten")
        return None
    if args.serving_mode not in (None, "existing") or args.deployment_timeout != 600:
        raise PipelineError("Baseten evaluation supports existing endpoints only; omit Fireworks deployment options")
    if args.run_dir is not None:
        if any(value is not None for value in (args.model_id, args.deployment_id, args.max_seq_len, args.tuned_model)):
            raise PipelineError("--run-dir uses the saved Baseten endpoint; omit --model-id, --deployment-id, --max-seq-len, and --tuned-model")
        endpoint, args.tuned_model = baseten_deployment.load_endpoint(args.run_dir)
        return endpoint
    if args.model_id is None or args.deployment_id is None or args.max_seq_len is None:
        raise PipelineError("Baseten evaluation requires --run-dir or --model-id, --deployment-id, and --max-seq-len")
    endpoint = BasetenEndpoint(args.model_id, args.deployment_id, args.max_seq_len)
    endpoint.validate()
    return endpoint


def main(argv: list[str] | None = None) -> None:
    parser = _parser()
    arguments = list(sys.argv[1:] if argv is None else argv)
    if arguments[:1] == ["dataset"] and len(arguments) > 1 and arguments[1] in (*dataset_workflow.STAGES, "resume"):
        flags = {argument.split("=", 1)[0] for argument in arguments[2:]}
        for old, replacement in {"--run-dir": "dataset pull DIR", "--output": "dataset pull DIR",
                                 "--triage-dir": "dataset push DIR", "--output-dir": "dataset triage DIR"}.items():
            if old in flags:
                parser.error(f"dataset commands take the directory as an argument, not {old}; use {replacement}")
        if arguments[1] == "triage" and flags & {"--workspace-id", "--project-id", "--start-time", "--end-time", "--filter", "--target-count", "--max-candidates", "--seed"}:
            parser.error("triage uses saved local trajectories; run dataset pull DIR with source flags first")
    args = parser.parse_args(arguments)
    activity = ExitStack()
    try:
        if args.command not in {"doctor", "models", "status", "logs"}:
            receipt = data_rights.require_acknowledgment()
            if args.command == "acknowledge-data-rights":
                print(json.dumps(receipt, indent=2, sort_keys=True))
                return
        command = " ".join(filter(None, (args.command, getattr(args, f"{args.command}_command", None))))
        activity.enter_context(command_status(f"Running {command}"))
        if getattr(args, "provider", None) == "sagemaker" and args.command in {"deploy", "undeploy"}:
            raise PipelineError("Use smithtune aws deploy-plan/deploy/invoke/undeploy for SageMaker endpoints")
        if args.command == "status":
            value = controller.status(args.run_dir)
        elif args.command == "logs":
            controller.logs(args.run_dir, tail=args.tail, follow=args.follow)
            return
        elif args.command == "doctor":
            value = diagnose()
        elif args.command == "aws":
            value = _aws_command(args)
        elif args.command == "models":
            profiles = {"baseten": BASETEN_MODEL_SPECS, "fireworks": FIREWORKS_MODEL_SPECS, "sagemaker": SAGEMAKER_MODEL_SPECS, "tinker": TINKER_MODEL_SPECS}
            value = {
                "source": "smithtune_support_registry",
                "live_availability_checked": False,
                "models": [
                    {
                        "provider": provider,
                        "alias": alias,
                        "model_id": model.base_model,
                        "training_context_limit": model.training_context_limit,
                        **({
                            "experimental": True, "hardware_validated": False,
                            "engine": resolve_recipe(alias).engine.name,
                            "cpu_supported": resolve_recipe(alias).allow_cpu,
                        } if provider == "sagemaker" else {}),
                    }
                    for provider, specs in sorted(profiles.items())
                    if args.provider is None or args.provider == provider
                    for alias, model in sorted(specs.items())
                ],
            }
        elif args.command == "dataset":
            if args.dataset_command == "publish-splits":
                value = reporting.publish_prepared_splits(args.data_dir)
            else:
                options = {key: getattr(args, key, None) for key in (
                    "workspace_id", "project_id", "start_time", "end_time", "filter", "target_count", "max_candidates", "no_triage", "supervision_scope",
                    "name", "dataset_id", "concurrency", "attempts", "max_output_tokens",
                )}
                options.update(judges=args.judges.split(",") if getattr(args, "judges", None) is not None else None,
                               rules=getattr(args, "rule", None), config_path=getattr(args, "config", None),
                               runner_mode=getattr(args, "runner", None), rubric_path=getattr(args, "rubric", None))
                value = dataset_workflow.run(args.dataset_command, args.directory,
                                             confirm=getattr(args, "confirm", False), **options)
        elif args.command == "prepare":
            contract = None
            if args.inference_contract is not None:
                try:
                    contract = load_inference_contract(args.inference_contract)
                except ContractError as exc:
                    raise PipelineError(f"invalid inference contract: {exc}") from exc
            provider = get_provider(args.provider)
            value = provider.prepare(
                args.workspace_id,
                args.dataset_id,
                args.data_dir,
                model_options=_model_options(args),
                reasoning_policy=args.reasoning_policy,
                inference_contract=contract,
                source_workspace_id=args.source_workspace_id,
                split_from=args.split_from,
                validation_fraction=args.validation_fraction,
                test_fraction=args.test_fraction,
                fetch=not args.no_fetch,
                check_render=not args.skip_render_check,
                sync_splits=not args.no_sync_splits,
            )
        elif args.command == "plan":
            provider = get_provider(args.provider)
            value = provider.plan(args.data_dir, args.run_id, _settings_from_args(args), **_training_replay(args))
        elif args.command == "train":
            provider = get_provider(args.provider)
            run_id = args.run_id
            if run_id is None:
                run_id = f"sft-{datetime.now(UTC):%Y%m%d-%H%M%S}-{uuid.uuid4().hex[:12]}"
            run_dir = args.run_dir
            if run_dir is None:
                if run_id in {"", ".", ".."} or "/" in run_id or "\\" in run_id:
                    raise PipelineError("run ID must be a single directory name when --run-dir is omitted")
                run_dir = Path.cwd() / "runs" / run_id
            print(f"Run ID: {run_id}\nRun directory: {run_dir.resolve()}", file=sys.stderr)
            settings, replay = _settings_from_args(args), _training_replay(args)
            if args.detach:
                if not args.confirm:
                    raise PipelineError("detached training requires --confirm")
                plan = provider.plan(args.data_dir, run_id, settings, **replay)
                execution = plan.get("execution", {})
                requires_client = execution.get("requires_active_client") if isinstance(execution, dict) else None
                if not isinstance(requires_client, bool):
                    raise PipelineError("training plan must declare execution.requires_active_client as a boolean")
                if not requires_client:
                    raise PipelineError("this training workflow does not require a detached controller")
                values = {**vars(args), "data_dir": args.data_dir.resolve(), "run_dir": run_dir.resolve(), "run_id": run_id}
                worker_arguments = ["train"]
                for name, value in values.items():
                    if name in {"command", "detach"} or value is None or value is False:
                        continue
                    flag = f"--{name.replace('_', '-')}"
                    worker_arguments.append(flag if value is True else f"{flag}={value}")
                result = controller.launch(worker_arguments, run_dir, run_id, args.provider)
            else:
                result = provider.train(
                    args.data_dir, run_dir, run_id, settings, confirm=args.confirm,
                    init_from_checkpoint=args.init_from_checkpoint, **replay,
                )
            value = {**result, "run_id": run_id, "run_dir": str(run_dir.resolve())}
        elif args.command in ("deploy", "undeploy") and args.provider == "tinker":
            raise PipelineError(
                f"smithtune cannot {args.command} Tinker checkpoints yet; Tinker training and evaluation "
                "need no deployment. Use --provider tinker with evaluate to compare the checkpoint with its base model"
            )
        elif args.command == "deploy":
            fireworks_options = (args.account_id, args.output_model_id, args.deployment_id, args.deployment_shape)
            if args.provider == "baseten":
                if any(value is not None for value in fireworks_options):
                    raise PipelineError("Baseten deploy does not accept --account-id, --output-model-id, --deployment-id, or --deployment-shape")
                if args.accelerator is None or args.max_seq_len is None:
                    raise PipelineError("Baseten deploy requires --accelerator and --max-seq-len")
                value = baseten_deployment.deploy(
                    args.run_dir, accelerator=args.accelerator, max_seq_len=args.max_seq_len,
                    timeout=args.deployment_timeout if args.deployment_timeout is not None else 1800,
                    confirm=args.confirm,
                )
            else:
                if any(value is not None for value in (args.accelerator, args.max_seq_len)):
                    raise PipelineError("--accelerator and --max-seq-len require --provider baseten")
                if not all(fireworks_options[:3]):
                    raise PipelineError("Fireworks deploy requires --account-id, --output-model-id, and --deployment-id")
                value = FireworksProvider().deploy(
                    args.run_dir, *fireworks_options, confirm=args.confirm,
                    timeout=args.deployment_timeout if args.deployment_timeout is not None else 1800,
                )
        elif args.command in ("eval-plan", "evaluate") and args.provider == "sagemaker":
            if args.output_dir is None:
                if args.run_dir is None:
                    raise PipelineError("supply --run-dir or --output-dir")
                args.output_dir = args.run_dir / "replay"
            value = _run_sagemaker_evaluation(args)
        elif args.command in ("eval-plan", "evaluate") and args.provider == "fireworks":
            if args.output_dir is None:
                if args.run_dir is None:
                    raise PipelineError("supply --run-dir or --output-dir")
                args.output_dir = _default_replay_dir(args)
            value = _run_fireworks_evaluation(args)
        elif args.command in ("eval-plan", "evaluate") and args.provider == "tinker":
            if args.output_dir is None:
                if args.run_dir is None:
                    raise PipelineError("supply --run-dir or --output-dir")
                args.output_dir = _default_replay_dir(args)
            value = _run_tinker_sampler_evaluation(args)
        elif args.command in ("eval-plan", "evaluate") and (
            args.serving_mode == "sampler" or (
                args.serving_mode is None and args.model_id is None and args.deployment_id is None
            )
        ):
            if args.output_dir is None:
                if args.run_dir is None:
                    raise PipelineError("supply --run-dir or --output-dir")
                args.output_dir = _default_replay_dir(args)
            value = _run_baseten_sampler_evaluation(args)
        elif args.command in ("eval-plan", "evaluate") and args.checkpoint_step is not None:
            raise PipelineError("--checkpoint-step requires sampler replay; Baseten endpoints serve their deployed checkpoint")
        elif args.command == "eval-plan":
            if args.output_dir is None:
                if args.run_dir is None:
                    raise PipelineError("supply --run-dir or --output-dir")
                args.output_dir = _default_replay_dir(args)
            temporary_plan = _temporary_baseten_plan(args)
            baseten_endpoint = None if temporary_plan is not None else _eval_baseten_endpoint(args)
            context = {"baseten_context_limit": temporary_plan["settings"]["max_seq_len"]} if temporary_plan is not None else {}
            if args.run_dir is not None:
                baseten_deployment.validate_evaluation_model(args.run_dir, args.data_dir)
            with output_lock(args.output_dir):
                value = replay_evaluation.prepare_replay_evaluation(
                    args.data_dir,
                    args.output_dir,
                    args.max_points_per_trajectory,
                    args.max_output_tokens,
                    baseten_endpoint=baseten_endpoint,
                    **context,
                )
                if temporary_plan is not None:
                    value["deployment"] = temporary_plan
                    _json_dump(args.output_dir / "plan.json", value)
        elif args.command == "evaluate":
            if args.output_dir is None:
                if args.run_dir is None:
                    raise PipelineError("supply --run-dir or --output-dir")
                args.output_dir = _default_replay_dir(args)
            temporary_plan = _temporary_baseten_plan(args)
            if temporary_plan is not None:
                value = _run_temporary_evaluation(args, temporary_plan)
            else:
                baseten_endpoint = _eval_baseten_endpoint(args)
                if not args.tuned_model:
                    raise PipelineError("evaluate requires --tuned-model, or --provider baseten with --run-dir")
                value = _run_evaluation(args, baseten_endpoint, args.tuned_model)
        else:
            if args.provider == "baseten":
                if args.account_id is not None or args.deployment_id is not None:
                    raise PipelineError("Baseten undeploy uses --run-dir; omit --account-id and --deployment-id")
                if args.run_dir is None:
                    raise PipelineError("Baseten undeploy requires --run-dir")
                value = baseten_deployment.undeploy(args.run_dir, confirm=args.confirm)
            else:
                if args.run_dir is not None:
                    raise PipelineError("undeploy --run-dir requires --provider baseten")
                if not args.account_id or not args.deployment_id:
                    raise PipelineError("Fireworks undeploy requires --account-id and --deployment-id")
                FireworksProvider().undeploy(args.account_id, args.deployment_id, confirm=args.confirm)
                value = {"status": "deleted", "deployment_id": args.deployment_id}
    except (PipelineError, BasetenRuntimeError, TinkerRuntimeError, subprocess.CalledProcessError) as exc:
        activity.close()
        # Runtime failures are not usage mistakes; keep argparse's status without its usage banner.
        parser.exit(2, f"{parser.prog}: error: {exc}\n")
    finally:
        activity.close()
    print(json.dumps(value, indent=2, sort_keys=True))
    if args.command == "dataset" and value.get("status") == "incomplete":
        raise SystemExit(1)


if __name__ == "__main__":
    main()
