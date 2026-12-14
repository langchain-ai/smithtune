"""Offline SageMaker request/lifecycle tests. No AWS resource is created."""

from dataclasses import asdict, replace
import json
from types import SimpleNamespace
from typing import ClassVar

import pytest

from smithtune import cli, rendering
from smithtune.artifacts import _json_dump, _jsonl_dump, _load_json, _load_jsonl
from smithtune.providers import get_provider, sagemaker as aws
from smithtune.providers.sagemaker import provider as aws_provider
from smithtune.providers.base import ModelOptions, ModelSpec, PipelineError, TrainingOptions
from smithtune.providers.baseten.provider import MODEL_SPECS as BASETEN_MODELS
from smithtune.training.hf_sft import as_example, read_bundle, render_conversations
from tests.binding_fixtures import bound_row


def config(**kwargs):
    return aws.AWSJobConfig(**({
        "region": "us-east-1", "role_arn": "arn:aws:iam::123456789012:role/SmithTune",
        "training_image": "123456789012.dkr.ecr.us-east-1.amazonaws.com/smithtune@sha256:" + "a" * 64,
        "s3_prefix": "s3://smithtune-test/jobs", "instance_type": "ml.g6e.2xlarge",
        "max_runtime_seconds": 600,
    } | kwargs))


def fallback_config(**kwargs):
    return config(**({"instance_type": None, "max_pending_seconds": 1800,
                     "instance_preferences": [
                         {"instance_type": "ml.g6e.2xlarge", "hourly_rate_usd": 2.8},
                         {"instance_type": "ml.g6e.4xlarge", "hourly_rate_usd": 3.76},
                     ]} | kwargs))


def prepared(root, profile="qwen3p5-9b"):
    model = replace(aws.MODEL_SPECS[profile], max_seq_len=4096, trainer_max_seq_len=4096,
                    template_sha256="b" * 64, rendering_version="synthetic-test-renderer")
    manifest = {
        "schema_version": 2, "target_policy": "each_assistant_once", "tool_policy": "per_assistant",
        "conversion": {"reasoning_policy": "omit"}, "langsmith": {"examples": 3},
        "model": asdict(model), "provider": {"name": "sagemaker", "renderer": model.renderer,
                                             "tokenizer_revision": model.tokenizer_revision},
        "split": {"train": 1, "validation": 1, "test": 1}, "audit": {"max_context_tokens": 12},
    }
    _json_dump(root / "prepared/manifest.json", manifest)
    for split in ("train", "validation", "test"):
        _jsonl_dump(root / f"prepared/{split}.jsonl", [bound_row({
            "messages": [{"role": "user", "content": "Calculate"},
                         {"role": "assistant", "tool_calls": [{"id": "c1", "type": "function", "function": {"name": "calc", "arguments": "{}"}}]},
                         {"role": "tool", "tool_call_id": "c1", "content": "42"},
                         {"role": "assistant", "content": "42"}],
            "tools": [{"type": "function", "function": {"name": "calc", "parameters": {"type": "object", "properties": {}}}}],
            "_source": {"example_id": split, "source_key": ["workspace", "project", "thread", split],
                        "source_scope": "thread", "source_scope_id": split},
        })])
    write_token_cache(root, model)
    return model


def nested_renderer():
    """Each target repeats the earlier conversation exactly, as GLM, DeepSeek and Qwen3.8 templates do."""
    def render(messages, tools=None, final_target=False):
        size = 2 * len(messages)
        return [SimpleNamespace(token_ids=list(range(1, size + 1)), token_weights=[0] * (size - 1) + [1])]
    return SimpleNamespace(render=render)


def write_token_cache(root, model, datum=([1, 2, 3, 4], [0, 1, 0, 1]), renderer=None):
    """What plan() renders on a cache miss, produced without a real tokenizer."""
    from smithtune.training.contracts import PREPARED_FILES, sha256_file
    from smithtune.training.tokens import write_token_files

    renderer = renderer or SimpleNamespace(render=lambda messages, tools=None, final_target=False: [
        SimpleNamespace(token_ids=list(datum[0]), token_weights=list(datum[1]))])
    rows = {split: _load_jsonl(root / f"prepared/{split}.jsonl") for split in ("train", "validation")}
    return write_token_files(rows, model, renderer, root / "tokens",
                             prepared_sha256={name: sha256_file(root / "prepared" / name) for name in PREPARED_FILES})


class MissingJob(Exception):
    response: ClassVar[dict] = {"Error": {"Code": "ResourceNotFound"}}


class FakeAWS:
    def __init__(self, *, timeout=False, occupied=False):
        self.calls = []
        self.timeout = timeout
        self.occupied = occupied
        self.request = None

    def client(self, name):
        return self

    def get_caller_identity(self):
        return {"Account": "123456789012"}

    def describe_training_job(self, **kwargs):
        self.calls.append(("describe", kwargs))
        if self.request is None:
            raise MissingJob()
        return self.request | {
            "TrainingJobStatus": "InProgress", "TrainingJobArn": "arn:aws:sagemaker:us-east-1:123456789012:training-job/sft-test",
            "SecondaryStatus": "Training",
        }

    def list_objects_v2(self, **kwargs):
        return {"KeyCount": 1 if self.occupied else 0}

    def upload_file(self, *args, **kwargs):
        self.calls.append(("upload", args))

    def create_training_job(self, **kwargs):
        self.calls.append(("create", kwargs))
        self.request = kwargs
        if self.timeout:
            raise TimeoutError("simulated lost submission response")
        return {"TrainingJobArn": "arn:aws:sagemaker:us-east-1:123456789012:training-job/sft-test"}

    def stop_training_job(self, **kwargs):
        self.calls.append(("stop", kwargs))


def test_plan_is_offline_and_contains_a_valid_aws_request(tmp_path):
    prepared(tmp_path)
    provider = aws.SageMakerProvider(session_factory=lambda _: pytest.fail("planning contacted AWS"))
    plan = provider.plan(tmp_path, "sft-test", aws.SageMakerSFTSettings(aws=config(hourly_rate_usd=6)))
    assert plan["cost"]["runtime_compute_estimate_usd"] == 1
    assert plan["worker_settings"]["lora_rank"] == 8
    assert plan["create_training_job"]["StoppingCondition"] == {"MaxRuntimeInSeconds": 600}
    assert set(plan["input_sha256"]) == {"manifest.json", "train.jsonl", "validation.jsonl", "test.jsonl",
                                         "tokens/manifest.json", "tokens/train.jsonl", "tokens/validation.jsonl"}
    botocore = pytest.importorskip("botocore.session")
    from botocore.validate import validate_parameters
    shape = botocore.Session().get_service_model("sagemaker").operation_model("CreateTrainingJob").input_shape
    validate_parameters(plan["create_training_job"], shape)


@pytest.mark.parametrize("changes", [
    {"instance_count": 2}, {"max_runtime_seconds": 0}, {"max_runtime_seconds": True},
    {"hourly_rate_usd": float("nan")}, {"s3_prefix": "s3://bucket"},
    {"s3_prefix": "s3://bucket/path/../other"}, {"training_image": "image:latest"},
    {"role_arn": "user"}, {"security_group_ids": ["sg-abcd"]},
])
def test_invalid_configs_rejected(changes):
    with pytest.raises(PipelineError):
        config(**changes).validate()


def test_fallback_plan_is_one_native_job_with_conservative_cost(tmp_path):
    prepared(tmp_path)
    provider = aws.SageMakerProvider(session_factory=lambda _: pytest.fail("planning contacted AWS"))
    plan = provider.plan(tmp_path, "fallback", aws.SageMakerSFTSettings(aws=fallback_config()))
    request = plan["create_training_job"]
    assert request["ResourceConfig"] == {
        "InstanceCount": 1, "VolumeSizeInGB": 100,
        "InstancePreferences": [{"InstanceType": "ml.g6e.2xlarge"}, {"InstanceType": "ml.g6e.4xlarge"}],
    }
    assert "EnableManagedSpotTraining" not in request
    assert request["StoppingCondition"] == {"MaxRuntimeInSeconds": 600, "MaxPendingTimeInSeconds": 1800}
    assert plan["cost"]["hourly_rate_usd"] == 3.76
    assert plan["cost"]["runtime_compute_estimate_usd"] == pytest.approx(3.76 / 6)
    assert [v["hourly_rate_usd"] for v in plan["cost"]["instance_options"]] == [2.8, 3.76]
    botocore = pytest.importorskip("botocore.session")
    from botocore.validate import validate_parameters
    shape = botocore.Session().get_service_model("sagemaker").operation_model("CreateTrainingJob").input_shape
    validate_parameters(request, shape)
    path = tmp_path / "aws.json"
    _json_dump(path, asdict(fallback_config()))
    assert aws.AWSJobConfig.read(path) == fallback_config()


@pytest.mark.parametrize("changes", [
    {"instance_type": "ml.g6e.2xlarge"}, {"hourly_rate_usd": 2.8},
    {"instance_preferences": []}, {"instance_preferences": None},
    {"instance_preferences": ["ml.g6e.2xlarge"]},
    {"instance_preferences": [{"instance_type": "ml.g6e.2xlarge"}]},
    {"instance_preferences": [{"instance_type": "ml.t3.medium", "hourly_rate_usd": 1}]},
    {"instance_preferences": [{"instance_type": "ml.g6e.2xlarge", "hourly_rate_usd": float("nan")}]},
    {"instance_preferences": [{"instance_type": "ml.g6e.2xlarge", "hourly_rate_usd": True}]},
    {"instance_preferences": [{"instance_type": "ml.g6e.2xlarge", "hourly_rate_usd": 2.8}] * 2},
    {"instance_preferences": [{"instance_type": f"ml.g6e.{n}xlarge", "hourly_rate_usd": n} for n in range(1, 7)]},
    {"max_pending_seconds": None}, {"max_pending_seconds": 600},
    {"max_pending_seconds": True}, {"max_pending_seconds": 2_419_201},
    {"instance_count": 2},
])
def test_fallback_rejects_ambiguous_unpriced_or_unbounded_options(changes):
    with pytest.raises(PipelineError):
        fallback_config(**changes).validate()


def test_fallback_status_reports_selected_instance_without_resubmitting(tmp_path):
    prepared(tmp_path)
    remote = FakeAWS()
    provider = aws.SageMakerProvider(session_factory=lambda _: remote)
    run = tmp_path / "run"
    provider.train(tmp_path, run, "sft-test", aws.SageMakerSFTSettings(aws=fallback_config()), confirm=True)
    assert provider.status(run)["selected_instance_type"] is None
    remote.request["ResourceConfig"].update(SelectedInstanceType="ml.g6e.4xlarge", SelectedInstanceCount=1)
    status = provider.status(run)
    assert status["selected_instance_type"] == "ml.g6e.4xlarge"
    assert status["selected_hourly_rate_usd"] == 3.76
    assert status["selected_instance_count"] == 1
    assert provider.status(run, stop=True, confirm=True)["status"] == "Stopping"
    assert sum(call[0] == "create" for call in remote.calls) == 1


@pytest.mark.parametrize("changes", [
    {"SelectedInstanceType": "ml.p5.48xlarge", "SelectedInstanceCount": 1},
    {"SelectedInstanceType": "ml.g6e.4xlarge", "SelectedInstanceCount": 2},
    {"InstancePreferences": [{"InstanceType": "ml.g6e.8xlarge"}]},
])
def test_fallback_rejects_changed_remote_allocation_before_stopping(tmp_path, changes):
    prepared(tmp_path)
    remote = FakeAWS()
    provider = aws.SageMakerProvider(session_factory=lambda _: remote)
    run = tmp_path / "run"
    provider.train(tmp_path, run, "sft-test", aws.SageMakerSFTSettings(aws=fallback_config()), confirm=True)
    remote.request["ResourceConfig"].update(changes)
    with pytest.raises(PipelineError, match="resources|allocation"):
        provider.status(run, stop=True, confirm=True)
    assert not any(call[0] == "stop" for call in remote.calls)


def test_submit_requires_confirmation_before_any_remote_action(tmp_path):
    provider = aws.SageMakerProvider(session_factory=lambda _: pytest.fail("contacted AWS"))
    with pytest.raises(PipelineError, match="paid resources"):
        provider.train(tmp_path, tmp_path / "run", "sft-test", None, confirm=False)
    assert not (tmp_path / "run").exists()


def test_submit_freezes_input_and_status_can_reconnect_and_stop(tmp_path):
    prepared(tmp_path)
    remote = FakeAWS()
    provider = aws.SageMakerProvider(session_factory=lambda _: remote)
    run = tmp_path / "run"
    result = provider.train(tmp_path, run, "sft-test", aws.SageMakerSFTSettings(aws=config()), confirm=True)
    assert result["status"] == "Submitted"
    assert len([c for c in remote.calls if c[0] == "upload"]) == 8  # four prepared files, three token files, bundle.json
    assert _load_json(run / "input/bundle.json")["schema_version"] == 2
    assert read_bundle(run / "input")[1].provider == "sagemaker"
    training = _load_json(run / "input/bundle.json")["training"]
    assert training == _load_json(run / "plan.json")["training"]
    assert training["model_revision"] == _load_json(tmp_path / "prepared/manifest.json")["model"]["tokenizer_revision"]
    assert training["prepared_manifest_uri"] == "s3://smithtune-test/jobs/sft-test/input/prepared/manifest.json"
    assert training["lora_rank"] == 8 and training["lora_alpha"] == 16
    assert training["target_modules"] == ["q_proj", "k_proj", "v_proj", "o_proj"]
    assert "aws" not in training["settings"] and "trainer_backend" not in training["settings"]
    assert provider.status(run)["status"] == "InProgress"
    assert provider.status(run, stop=True, confirm=True)["status"] == "Stopping"
    assert sum(c[0] == "create" for c in remote.calls) == 1
    assert sum(c[0] == "stop" for c in remote.calls) == 1
    with pytest.raises(PipelineError, match="new or empty"):
        provider.train(tmp_path, run, "another", aws.SageMakerSFTSettings(aws=config()), confirm=True)


@pytest.mark.parametrize("changed", [
    {"lora_alpha": 99}, {"target_modules": ["q_proj"]}, {"model_revision": "different"},
    {"settings": {"batch_size": 999}}, {"schema_version": 2},
])
def test_worker_rejects_drift_between_portable_training_description_and_recipe(tmp_path, changed):
    prepared(tmp_path)
    run = tmp_path / "run"
    provider = aws.SageMakerProvider(session_factory=lambda _: FakeAWS())
    provider.train(tmp_path, run, "sft-test", aws.SageMakerSFTSettings(aws=config()), confirm=True)
    bundle_path = run / "input/bundle.json"
    bundle = _load_json(bundle_path)
    bundle["training"].update(changed)
    _json_dump(bundle_path, bundle)
    with pytest.raises(PipelineError, match="training specification"):
        read_bundle(run / "input")
    # Old pilot bundles have no shared description and remain readable.
    del bundle["training"]
    _json_dump(bundle_path, bundle)
    assert read_bundle(run / "input")[1].provider == "sagemaker"


def test_submission_timeout_keeps_receipt_and_does_not_retry(tmp_path):
    prepared(tmp_path)
    remote = FakeAWS(timeout=True)
    provider = aws.SageMakerProvider(session_factory=lambda _: remote)
    run = tmp_path / "run"
    with pytest.raises(PipelineError, match="may still be running"):
        provider.train(tmp_path, run, "sft-test", aws.SageMakerSFTSettings(aws=config()), confirm=True)
    assert _load_json(run / "job.json")["status"] == "submission_pending"
    assert provider.status(run)["status"] == "InProgress"
    assert sum(c[0] == "create" for c in remote.calls) == 1


def test_refuses_to_overwrite_existing_s3_run(tmp_path):
    prepared(tmp_path)
    remote = FakeAWS(occupied=True)
    with pytest.raises(PipelineError, match="prefix already contains"):
        aws.SageMakerProvider(session_factory=lambda _: remote).train(
            tmp_path, tmp_path / "run", "sft-test", aws.SageMakerSFTSettings(aws=config()), confirm=True,
        )
    assert not any(call[0] in {"upload", "create"} for call in remote.calls)


def test_altered_bundle_and_remote_identity_are_rejected(tmp_path):
    prepared(tmp_path)
    remote = FakeAWS()
    provider = aws.SageMakerProvider(session_factory=lambda _: remote)
    run = tmp_path / "run"
    provider.train(tmp_path, run, "sft-test", aws.SageMakerSFTSettings(aws=config()), confirm=True)
    with (run / "input/prepared/train.jsonl").open("a") as f:
        f.write("\n")
    with pytest.raises(PipelineError, match="checksum"):
        read_bundle(run / "input")
    remote.request["RoleArn"] = "arn:aws:iam::123456789012:role/Other"
    with pytest.raises(PipelineError, match="does not match"):
        provider.status(run, stop=True, confirm=True)
    assert not any(call[0] == "stop" for call in remote.calls)


def test_rejects_source_leakage_and_provider_mismatch(tmp_path):
    prepared(tmp_path)
    source = tmp_path / "prepared/train.jsonl"
    (tmp_path / "prepared/validation.jsonl").write_bytes(source.read_bytes())
    with pytest.raises(PipelineError, match="multiple splits"):
        aws.load_prepared(tmp_path)
    prepared(tmp_path)
    manifest = _load_json(tmp_path / "prepared/manifest.json")
    manifest["provider"]["name"] = "baseten"
    _json_dump(tmp_path / "prepared/manifest.json", manifest)
    with pytest.raises(PipelineError, match="provider mismatch"):
        aws.load_prepared(tmp_path)


def test_cli_wires_aws_settings_and_rejects_unsupported_operations(tmp_path, capsys):
    path = tmp_path / "aws.json"
    _json_dump(path, asdict(config()))
    parser = cli._parser()
    args = parser.parse_args(["plan", "--provider", "sagemaker", "--aws-config", str(path)])
    assert cli._settings_from_args(args).aws == config()
    for provider in ("fireworks", "baseten", "tinker"):
        args = parser.parse_args(["plan", "--provider", provider, "--aws-config", str(path)])
        with pytest.raises(PipelineError, match="requires --provider sagemaker"):
            cli._settings_from_args(args)
    cli.main(["models", "list", "--provider", "sagemaker"])
    listed = json.loads(capsys.readouterr().out)["models"]
    assert {model["alias"] for model in listed} == {
        "qwen3p5-9b", "qwen3p5-0p8b-test", "qwen3p8-27b", "lfm2p5-350m", "lfm2p5-1p2b-instruct",
        "llama3p2-1b-instruct", "llama3p2-3b-instruct", "ministral3-3b-instruct",
    }
    assert all(model["experimental"] and not model["hardware_validated"] for model in listed)
    assert all(model["engine"] == "hf-peft" for model in listed)
    assert {model["alias"] for model in listed if model["cpu_supported"]} == {
        "lfm2p5-350m", "lfm2p5-1p2b-instruct", "qwen3p5-0p8b-test",
        "llama3p2-1b-instruct", "llama3p2-3b-instruct", "ministral3-3b-instruct",
    }
    with pytest.raises(SystemExit):
        cli.main(["undeploy", "--provider", "sagemaker", "--confirm"])
    assert "SageMaker endpoints" in capsys.readouterr().err


def test_model_context_requires_explicit_selection_and_reuses_baseten_formatter():
    provider = get_provider("sagemaker")
    with pytest.raises(PipelineError, match="explicit --max-seq-len"):
        provider.model_from_options(ModelOptions(model="qwen3p5-9b"))
    spec = provider.model_from_options(ModelOptions(model="qwen3p5-9b", max_seq_len=4096))
    assert spec.renderer == BASETEN_MODELS[spec.name].renderer
    assert rendering.rendering_version(spec) == rendering.rendering_version(BASETEN_MODELS[spec.name])


def test_prepare_reuses_dataset_pipeline_without_provider_service_calls(tmp_path, monkeypatch):
    from tests.test_provider_adapter import _write_raw_dataset

    _write_raw_dataset(tmp_path)
    monkeypatch.setattr(aws_provider, "resolve_rendering_model", lambda spec: replace(
        spec, template_sha256="b" * 64, rendering_version="synthetic-test-renderer",
    ))
    renderer = SimpleNamespace(render=lambda messages, tools=None, final_target=False: [SimpleNamespace(
        token_ids=[1, 2, 3, 4], token_weights=[0, 0, 1, 1],
    )])
    monkeypatch.setattr(rendering, "load_training_renderer", lambda _: renderer)
    provider = aws.SageMakerProvider(session_factory=lambda _: pytest.fail("prepare contacted AWS"))
    provider.prepare("workspace-id", "dataset-id", tmp_path,
                     model_options=ModelOptions(model="qwen3p5-9b", max_seq_len=4096),
                     fetch=False, sync_splits=False)
    manifest, rows = aws.load_prepared(tmp_path)
    assert manifest["provider"]["name"] == "sagemaker"
    assert manifest["audit"]["max_context_tokens"] == 4
    assert all(rows[split] for split in ("train", "validation", "test"))


def test_tool_context_is_preserved_and_masks_shift_only_once(tmp_path):
    model = prepared(tmp_path)
    rows = aws.load_prepared(tmp_path)[1]["train"]
    datum = SimpleNamespace(token_ids=[10, 11, 12, 13, 14, 15], token_weights=[0, 1, 1, 0, 0, 1])
    calls = []
    renderer = SimpleNamespace(render=lambda messages, tools=None, final_target=False: calls.append((messages, tools)) or [datum])
    examples = render_conversations(rows, model, renderer)[0]
    # Each assistant message renders once with its history and its own tools.
    assert calls == [(rows[0]["messages"][:2], rows[0]["tools"]), (rows[0]["messages"], rows[0]["tools"])]
    assert len(examples) == 2
    item = examples[0]
    assert item.input_ids == datum.token_ids
    # HF receives unshifted labels. Its loss shifts to [11, 12, -100, -100, 15].
    assert item.labels == [-100, 11, 12, -100, -100, 15]
    assert item.active_tokens == 3


@pytest.mark.parametrize("tokens,weights,limit", [
    ([1, 2, 3], [0, 0, 1], 2), ([1, 2], [1, 0], 2),
    ([1, 2], [0, float("nan")], 2), ([1, True], [0, 1], 2),
])
def test_worker_rejects_truncation_empty_targets_and_invalid_masks(tokens, weights, limit):
    with pytest.raises(PipelineError):
        as_example(SimpleNamespace(token_ids=tokens, token_weights=weights), limit)


def test_cpu_instances_are_restricted_by_recipe(tmp_path):
    from smithtune.training.contracts import model_revision
    cpu = config(instance_type="ml.m5.xlarge", hourly_rate_usd=0.23)
    provider = aws.SageMakerProvider(session_factory=lambda _: pytest.fail("planning contacted AWS"))
    settings = provider.settings_from_options(TrainingOptions(aws_config=_write_config(tmp_path, cpu)))
    assert settings.device == "cpu"
    prepared(tmp_path)
    with pytest.raises(PipelineError, match="requires a GPU"):
        provider.plan(tmp_path, "cpu-test", settings)
    prepared(tmp_path, profile="qwen3p5-0p8b-test")
    plan = provider.plan(tmp_path, "cpu-test", settings)
    assert plan["worker_settings"]["device"] == "cpu"
    assert plan["training"]["model_revision"] == model_revision(aws.MODEL_SPECS["qwen3p5-0p8b-test"])
    assert any("CPU training" in warning for warning in plan["warnings"])
    gpu = provider.settings_from_options(TrainingOptions(aws_config=_write_config(tmp_path, config())))
    assert gpu.device == "cuda:0"
    with pytest.raises(PipelineError, match="all GPU types or all CPU types"):
        fallback_config(instance_preferences=[{"instance_type": "ml.g6e.2xlarge", "hourly_rate_usd": 2.8},
                                              {"instance_type": "ml.m5.xlarge", "hourly_rate_usd": 0.23}]).validate()
    with pytest.raises(PipelineError, match="instance_type"):
        config(instance_type="ml.t3.medium").validate()


def _write_config(root, value):
    path = root / f"aws-{id(value)}.json"
    _json_dump(path, asdict(value))
    return path


def test_test_profile_shares_the_pinned_tokenizer_but_pins_its_own_weights():
    from smithtune.training.contracts import model_revision

    provider = get_provider("sagemaker")
    nine = provider.model_from_options(ModelOptions(model="Qwen/Qwen3.5-9B", max_seq_len=4096))
    small = provider.model_from_options(ModelOptions(model="Qwen/Qwen3.5-0.8B", max_seq_len=4096))
    assert nine.name == "qwen3p5-9b" and small.name == "qwen3p5-0p8b-test"
    assert small.tokenizer_model == nine.tokenizer_model and small.tokenizer_revision == nine.tokenizer_revision
    assert small.renderer == nine.renderer and small.base_model == "Qwen/Qwen3.5-0.8B"
    assert model_revision(small) != model_revision(nine) and len(model_revision(small)) == 40
    assert provider.model_from_options(ModelOptions(model="qwen3p5-0p8b-test", max_seq_len=64)).max_seq_len == 64
    with pytest.raises(PipelineError, match="no supported SageMaker model profile"):
        provider.model_from_options(ModelOptions(model="qwen3p5-99b", max_seq_len=64))


def test_plan_reports_sequences_and_warns_when_an_epoch_has_few_optimizer_steps(tmp_path):
    model = prepared(tmp_path)
    provider = aws.SageMakerProvider(session_factory=lambda _: pytest.fail("planning contacted AWS"))
    separate = provider.plan(tmp_path, "sft-test", aws.SageMakerSFTSettings(aws=config(), batch_size=1))
    # The default fixture's two targets are not prefixes of one another, so nothing merges.
    assert separate["training_examples"]["train"] == {
        "conversations": 1, "sequences": 2, "targets": 2, "tokens": 8, "per_target_tokens": 8,
        "supervised_tokens": 4, "max_sequence_tokens": 4}
    assert separate["training_examples"]["optimizer_steps_per_epoch"] == 2
    write_token_cache(tmp_path, model, renderer=nested_renderer())
    merged = provider.plan(tmp_path, "sft-test", aws.SageMakerSFTSettings(aws=config(), batch_size=1))
    assert merged["training_examples"]["train"] == {
        "conversations": 1, "sequences": 1, "targets": 2, "tokens": 8, "per_target_tokens": 12,
        "supervised_tokens": 2, "max_sequence_tokens": 8}
    assert merged["training_examples"]["single_pass"] is True
    assert merged["training_examples"]["optimizer_steps_per_epoch"] == 1
    assert any("Only 1 optimizer step(s) per epoch" in warning for warning in merged["warnings"])
    assert merged["input_sha256"]["tokens/train.jsonl"] != separate["input_sha256"]["tokens/train.jsonl"]
    expanded = provider.plan(tmp_path, "sft-test", aws.SageMakerSFTSettings(aws=config(), batch_size=1, single_pass=False))
    assert expanded["training_examples"]["optimizer_steps_per_epoch"] == 2
    assert expanded["worker_settings"]["single_pass"] is False
    assert expanded["input_sha256"] == merged["input_sha256"], "the switch must not need a second render"


def test_token_cache_renders_once_and_again_only_after_prepared_data_changes(tmp_path, monkeypatch):
    import shutil

    model = prepared(tmp_path)
    provider = aws.SageMakerProvider(session_factory=lambda _: pytest.fail("planning contacted AWS"))
    settings = aws.SageMakerSFTSettings(aws=config(), batch_size=1)
    renders = []

    def load(spec):
        renders.append(spec.name)
        return nested_renderer()

    monkeypatch.setattr(rendering, "load_training_renderer", load)
    provider.plan(tmp_path, "sft-test", settings)
    assert renders == [], "a current cache is reused"
    shutil.rmtree(tmp_path / "tokens")
    first = provider.plan(tmp_path, "sft-test", settings)
    assert renders == [model.name] and first["training_examples"]["train"]["sequences"] == 1
    provider.plan(tmp_path, "sft-test", settings)
    assert renders == [model.name]
    # A damaged token file or changed prepared data is never reused.
    with (tmp_path / "tokens/train.jsonl").open("a") as handle:
        handle.write("\n")
    provider.plan(tmp_path, "sft-test", settings)
    assert len(renders) == 2
    rows = _load_jsonl(tmp_path / "prepared/test.jsonl")
    _jsonl_dump(tmp_path / "prepared/test.jsonl", [dict(rows[0], note="changed")])
    provider.plan(tmp_path, "sft-test", settings)
    assert len(renders) == 3


def test_worker_rejects_token_files_from_other_prepared_data_or_changed_tokens(tmp_path):
    prepared(tmp_path)
    run = tmp_path / "run"
    provider = aws.SageMakerProvider(session_factory=lambda _: FakeAWS())
    provider.train(tmp_path, run, "sft-test", aws.SageMakerSFTSettings(aws=config()), confirm=True)
    assert read_bundle(run / "input")[0]["schema_version"] == 2
    bundle_path = run / "input/bundle.json"
    bundle = _load_json(bundle_path)
    # A token manifest that names other prepared data, with consistent bundle checksums.
    manifest_path = run / "input/tokens/manifest.json"
    manifest = _load_json(manifest_path)
    _json_dump(manifest_path, manifest | {"prepared_sha256": dict(manifest["prepared_sha256"], **{"train.jsonl": "0" * 64})})
    from smithtune.training.contracts import sha256_file
    _json_dump(bundle_path, bundle | {"files": bundle["files"] | {"tokens/manifest.json": sha256_file(manifest_path)}})
    with pytest.raises(PipelineError, match="not rendered from this bundle"):
        read_bundle(run / "input")
    _json_dump(manifest_path, manifest)
    _json_dump(bundle_path, bundle)
    read_bundle(run / "input")
    with (run / "input/tokens/validation.jsonl").open("a") as handle:
        handle.write("\n")
    with pytest.raises(PipelineError, match="checksum mismatch: tokens/validation.jsonl"):
        read_bundle(run / "input")
    # A version-1 bundle never lists token files, and version 2 always does.
    for version, files in ((1, bundle["files"]), (2, {name: digest for name, digest in bundle["files"].items() if not name.startswith("tokens/")})):
        _json_dump(bundle_path, bundle | {"schema_version": version, "files": files})
        with pytest.raises(PipelineError, match="bundle must identify"):
            read_bundle(run / "input")


def test_cli_rendering_switch_is_sagemaker_only(tmp_path):
    path = tmp_path / "aws.json"
    _json_dump(path, asdict(config()))
    parser = cli._parser()
    args = parser.parse_args(["plan", "--provider", "sagemaker", "--aws-config", str(path)])
    assert cli._settings_from_args(args).single_pass is True
    args = parser.parse_args(["plan", "--provider", "sagemaker", "--aws-config", str(path), "--aws-rendering", "per-target"])
    assert cli._settings_from_args(args).single_pass is False
    for provider in ("fireworks", "baseten", "tinker"):
        args = parser.parse_args(["plan", "--provider", provider, "--aws-rendering", "per-target"])
        with pytest.raises(PipelineError, match="requires --provider sagemaker"):
            cli._settings_from_args(args)
    with pytest.raises(PipelineError, match="single_pass"):
        aws.SageMakerSFTSettings(aws=config(), single_pass="yes").validate()


def test_engine_profile_drives_models_targets_and_bundle_identity(tmp_path):
    from smithtune.training.engines import HF_PEFT, RECIPES, resolve_recipe

    assert HF_PEFT.identity() == {"name": "hf-peft", "contract": 2} and HF_PEFT.max_instances == 1
    assert set(aws.MODEL_SPECS) == set(RECIPES) == {
        "qwen3p5-9b", "qwen3p5-0p8b-test", "qwen3p8-27b", "lfm2p5-350m", "lfm2p5-1p2b-instruct",
        "llama3p2-1b-instruct", "llama3p2-3b-instruct", "ministral3-3b-instruct",
    }
    assert all(spec.provider == "sagemaker" for spec in aws.MODEL_SPECS.values())
    assert all(resolve_recipe(name).engine == HF_PEFT for name in RECIPES)
    assert {name for name, recipe in RECIPES.items() if recipe.allow_cpu} == {
        "qwen3p5-0p8b-test", "lfm2p5-350m", "lfm2p5-1p2b-instruct",
        "llama3p2-1b-instruct", "llama3p2-3b-instruct", "ministral3-3b-instruct",
    }
    with pytest.raises(PipelineError, match="unsupported open-training worker profile"):
        resolve_recipe("glm-5p3-flash")
    prepared(tmp_path)
    run = tmp_path / "run"
    provider = aws.SageMakerProvider(session_factory=lambda _: FakeAWS())
    provider.train(tmp_path, run, "sft-test", aws.SageMakerSFTSettings(aws=config()), confirm=True)
    bundle_path = run / "input/bundle.json"
    bundle = _load_json(bundle_path)
    assert bundle["engine"] == _load_json(run / "plan.json")["engine"] == HF_PEFT.identity()
    for engine in ({"name": "miles", "contract": 2}, {"name": "hf-peft", "contract": 3}, None):
        _json_dump(bundle_path, bundle | {"engine": engine})
        with pytest.raises(PipelineError, match="different training engine"):
            read_bundle(run / "input")


PLAN_ARN = "arn:aws:sagemaker:us-east-1:123456789012:training-plan/b300-day"


def reserved_config(**kwargs):
    return config(**({"instance_type": "ml.p6-b300.48xlarge", "training_plan_arn": PLAN_ARN, "keep_alive_seconds": 1800,
                      "enable_remote_debug": True, "max_runtime_seconds": 80_000, "max_pending_seconds": 172_800} | kwargs))


@pytest.mark.parametrize("instance_type", ["ml.p6-b300.48xlarge", "ml.p6-b200.48xlarge", "ml.p6e-gb200.36xlarge", "ml.p5en.48xlarge"])
def test_hyphenated_gpu_families_are_valid_instance_types(instance_type):
    config(instance_type=instance_type).validate()
    assert config(instance_type=instance_type).uses_gpu()


@pytest.mark.parametrize("changes", [
    {"instance_type": "ml.p6-.48xlarge"}, {"instance_type": "ml.p6-b300-x.48xlarge"}, {"max_runtime_seconds": 432_001},
    {"keep_alive_seconds": 0}, {"keep_alive_seconds": 3601}, {"keep_alive_seconds": True}, {"enable_remote_debug": "yes"},
    {"training_plan_arn": "arn:aws:sagemaker:us-west-2:123456789012:training-plan/other-region"},
    {"training_plan_arn": "arn:aws:sagemaker:us-east-1:999999999999:training-plan/other-account"},
    {"training_plan_arn": "arn:aws:sagemaker:us-east-1:123456789012:training-job/not-a-plan"},
    {"training_plan_arn": PLAN_ARN, "instance_type": "ml.g6e.2xlarge"},
])
def test_reserved_job_settings_are_bounded(changes):
    reserved_config().validate()
    config(max_runtime_seconds=432_000, max_pending_seconds=2_419_200).validate()
    with pytest.raises(PipelineError):
        reserved_config(**changes).validate()


def test_training_plan_cannot_be_combined_with_instance_preferences():
    with pytest.raises(PipelineError, match="one fixed ml.p"):
        fallback_config(training_plan_arn=PLAN_ARN).validate()


def test_reserved_plan_request_and_prepaid_cost(tmp_path):
    prepared(tmp_path)
    provider = aws.SageMakerProvider(session_factory=lambda _: pytest.fail("planning contacted AWS"))
    plan = provider.plan(tmp_path, "sft-test", aws.SageMakerSFTSettings(aws=reserved_config()))
    request = plan["create_training_job"]
    assert request["ResourceConfig"] == {"InstanceType": "ml.p6-b300.48xlarge", "InstanceCount": 1, "VolumeSizeInGB": 100,
                                         "TrainingPlanArn": PLAN_ARN, "KeepAlivePeriodInSeconds": 1800}
    assert request["RemoteDebugConfig"] == {"EnableRemoteDebug": True}
    assert request["StoppingCondition"] == {"MaxRuntimeInSeconds": 80_000, "MaxPendingTimeInSeconds": 172_800}
    assert plan["cost"]["prepaid_training_plan"] == PLAN_ARN and plan["cost"]["runtime_compute_estimate_usd"] is None
    assert any("warm pool keeps the instance" in warning for warning in plan["warnings"])
    assert any("30 minutes before the training plan" in warning for warning in plan["warnings"])
    botocore = pytest.importorskip("botocore.session")
    from botocore.validate import validate_parameters
    shape = botocore.Session().get_service_model("sagemaker").operation_model("CreateTrainingJob").input_shape
    validate_parameters(request, shape)
    # Without the new settings the request is exactly what earlier receipts recorded.
    plain = provider.plan(tmp_path, "sft-test", aws.SageMakerSFTSettings(aws=config()))["create_training_job"]
    assert "RemoteDebugConfig" not in plain and set(plain["ResourceConfig"]) == {"InstanceType", "InstanceCount", "VolumeSizeInGB"}
    assert plain["Environment"] == {"SMITHTUNE_MAX_RUNTIME_SECONDS": "600"}
    assert "prepaid_training_plan" not in provider.plan(tmp_path, "sft-test", aws.SageMakerSFTSettings(aws=config()))["cost"]


def test_receipts_saved_before_the_new_settings_still_load_and_match(tmp_path):
    prepared(tmp_path)
    remote = FakeAWS()
    provider = aws.SageMakerProvider(session_factory=lambda _: remote)
    run = tmp_path / "run"
    provider.train(tmp_path, run, "sft-test", aws.SageMakerSFTSettings(aws=config()), confirm=True)
    receipt = _load_json(run / "job.json")
    for name in ("training_plan_arn", "keep_alive_seconds", "enable_remote_debug"):
        del receipt["aws"][name]  # an October receipt has none of these keys
    _json_dump(run / "job.json", receipt)
    assert provider.status(run)["status"] == "InProgress"
    assert "warm_pool" not in _load_json(run / "job.json")


def test_status_reports_the_warm_pool_and_stop_releases_it_after_the_job_ends(tmp_path):
    prepared(tmp_path)

    class Reserved(FakeAWS):
        state = "InProgress"
        pool = None

        def describe_training_job(self, **kwargs):
            result = super().describe_training_job(**kwargs) | {"TrainingJobStatus": self.state}
            return result if self.pool is None else result | {"WarmPoolStatus": self.pool}

        def update_training_job(self, **kwargs):
            self.calls.append(("update", kwargs))
            self.request["ResourceConfig"]["KeepAlivePeriodInSeconds"] = kwargs["ResourceConfig"]["KeepAlivePeriodInSeconds"]

    remote = Reserved()
    provider = aws.SageMakerProvider(session_factory=lambda _: remote)
    run = tmp_path / "run"
    provider.train(tmp_path, run, "sft-test", aws.SageMakerSFTSettings(aws=reserved_config()), confirm=True)
    remote.pool = {"Status": "InUse"}
    # Stopping a running job does not release the pool: AWS allows that only once it is Available.
    stopping = provider.status(run, stop=True, confirm=True)
    assert stopping["status"] == "Stopping" and stopping["warm_pool"]["release_requested"] is False
    assert not any(call[0] == "update" for call in remote.calls)
    remote.state, remote.pool = "Stopped", {"Status": "Available", "ResourceRetainedBillableTimeInSeconds": 240}
    waiting = provider.status(run)
    assert waiting["warm_pool"] | {"note": ""} == {"status": "Available", "billable_seconds": 240, "reused_by_job": None,
                                                     "release_requested": False, "note": ""}
    assert "Billed while Available" in waiting["warm_pool"]["note"]
    released = provider.status(run, stop=True, confirm=True)
    assert released["warm_pool"]["release_requested"] is True
    assert [call[1] for call in remote.calls if call[0] == "update"] == [
        {"TrainingJobName": "sft-test", "ResourceConfig": {"KeepAlivePeriodInSeconds": 0}}]
    assert sum(call[0] == "stop" for call in remote.calls) == 1
    # The shortened retention is still this job; a longer one is not.
    remote.pool = {"Status": "Terminated"}
    assert provider.status(run)["warm_pool"]["status"] == "Terminated"
    remote.request["ResourceConfig"]["KeepAlivePeriodInSeconds"] = 3600
    with pytest.raises(PipelineError, match="resources do not match"):
        provider.status(run)
    remote.request["ResourceConfig"].update(KeepAlivePeriodInSeconds=0, TrainingPlanArn=PLAN_ARN.replace("b300-day", "another"))
    with pytest.raises(PipelineError, match="resources do not match"):
        provider.status(run)


@pytest.mark.parametrize("name,tested", [
    ("llama3p2-1b-instruct", True), ("llama3p2-3b-instruct", False),
    ("ministral3-3b-instruct", True), ("lfm2p5-350m", False),
])
def test_gpu_test_warning_is_specific_to_the_checkpoint(tmp_path, name, tested):
    prepared(tmp_path, name)
    provider = aws.SageMakerProvider(session_factory=lambda _: pytest.fail("planning contacted AWS"))
    plan = provider.plan(tmp_path, "pilot", aws.SageMakerSFTSettings(aws=config()))
    assert any("full-size GPU training and replay are unverified" in note for note in plan["warnings"]) == (not tested)


def test_qwen38_plan_resolves_pinned_recipe_and_validates_every_instance(tmp_path):
    from smithtune.training.engines import HF_PEFT

    provider = aws.SageMakerProvider(session_factory=lambda _: pytest.fail("planning contacted AWS"))
    model = prepared(tmp_path, "qwen3p8-27b")
    assert provider.model_from_options(ModelOptions(model=model.base_model, max_seq_len=4096)).name == model.name
    gpu = config(instance_type="ml.g7e.4xlarge")
    args = ["plan", "--provider", "sagemaker", "--aws-config", str(_write_config(tmp_path, gpu))]
    for requested in ([], ["--aws-engine", "auto"], ["--aws-engine", "hf-peft"]):
        settings = cli._settings_from_args(cli._parser().parse_args(args + requested))
        plan = provider.plan(tmp_path, "pilot", settings)
        assert plan["engine"] == HF_PEFT.identity()
        assert plan["training"]["model_revision"] == model.tokenizer_revision
        assert plan["training"]["model"]["renderer"] == "hf_assistant"
        assert any("unverified" in note for note in plan["warnings"])
    with pytest.raises(PipelineError, match="requires training engine"):
        provider.plan(tmp_path, "pilot", replace(settings, engine="distributed"))
    pool = fallback_config(instance_preferences=[
        {"instance_type": gpu.instance_type, "hourly_rate_usd": 6},
        {"instance_type": "ml.g6e.4xlarge", "hourly_rate_usd": 4},
    ])
    with pytest.raises(PipelineError, match="ml.g6e.4xlarge"):
        provider.plan(tmp_path, "pilot", replace(settings, aws=pool))


@pytest.mark.parametrize("provider", ["fireworks", "baseten", "tinker"])
def test_engine_pin_is_sagemaker_only(provider):
    with pytest.raises(PipelineError, match="requires --provider sagemaker"):
        get_provider(provider).settings_from_options(TrainingOptions(aws_engine="hf-peft"))


def test_sagemaker_rejects_non_best_checkpoint_options():
    with pytest.raises(PipelineError, match="sampler_checkpoints"):
        aws.SageMakerProvider().settings_from_options(TrainingOptions(sampler_checkpoints="all"))
    with pytest.raises(PipelineError, match="checkpoint-step"):
        cli._run_sagemaker_evaluation(SimpleNamespace(checkpoint_step=2))


def test_qwen38_real_tokenizer_prepare_plan_and_tool_replay(tmp_path):
    import os

    if os.environ.get("SMITHTUNE_TOKENIZER_TESTS") != "1":
        pytest.skip("requires the pinned Qwen tokenizer")
    from tests.test_provider_adapter import _write_raw_dataset
    from tests.test_sagemaker_evaluation import REPLAY

    _write_raw_dataset(tmp_path, count=20)
    provider = aws.SageMakerProvider(session_factory=lambda _: pytest.fail("planning contacted AWS"))
    provider.prepare("workspace-id", "dataset-id", tmp_path,
                     model_options=ModelOptions(model="qwen3p8-27b", max_seq_len=4096),
                     fetch=False, sync_splits=False)
    settings = aws.SageMakerSFTSettings(aws=config(instance_type="ml.g7e.4xlarge"))
    plan = provider.plan(tmp_path, "pilot", settings, replay=REPLAY)
    assert plan["training_examples"]["train"]["supervised_tokens"] > 0
    assert plan["evaluation"]["cases"] > 0

    # Render two assistant actions with a real tool result between them. Compare
    # every original token and loss weight after expanding the merged sequence.
    from smithtune.training.tokens import read_token_split
    from smithtune.rendering import expand_token_sequence

    model = ModelSpec(**plan["model"])
    renderer = rendering.load_training_renderer(model)
    tools_dir = tmp_path / "tools"
    prepared(tools_dir, "qwen3p8-27b")
    row = _load_jsonl(tools_dir / "prepared/train.jsonl")[0]
    original = rendering.render_row_tokens(row, model, renderer=renderer, include_loss_mask=True, reduction="none")
    write_token_cache(tools_dir, model, renderer=renderer)
    merged = read_token_split(tools_dir / "tokens", "train", max_seq_len=4096)[0]
    assert len(original) == 2 and len(merged) == 1
    restored = expand_token_sequence(merged[0])
    assert [(e.token_ids, e.token_weights) for e in restored] == [(e.token_ids, e.token_weights) for e in original]


def test_old_cpu_bundle_with_shared_tokenizer_revision_still_loads(tmp_path):
    from smithtune.training.contracts import model_revision

    spec = prepared(tmp_path, "qwen3p5-0p8b-test")
    settings = aws.SageMakerSFTSettings(aws=config(instance_type="ml.m5.xlarge"), device="cpu")
    provider = aws.SageMakerProvider(session_factory=lambda _: FakeAWS())
    provider.train(tmp_path, tmp_path / "run", "cpu-test", settings, confirm=True)
    path = tmp_path / "run/input/bundle.json"
    bundle = _load_json(path)
    assert bundle["training"]["model_revision"] == model_revision(spec) != spec.tokenizer_revision
    bundle["training"]["model_revision"] = spec.tokenizer_revision
    _json_dump(path, bundle)
    assert read_bundle(path.parent)[1] == spec
    bundle["training"]["model_revision"] = "unknown"
    _json_dump(path, bundle)
    with pytest.raises(PipelineError, match="training specification"):
        read_bundle(path.parent)
