"""Answers generated in the job feed the shared replay evaluation; no serving resources."""
import json
from types import SimpleNamespace

import pytest

from smithtune import cli, rendering
from smithtune.artifacts import _json_dump, _jsonl_dump, _load_json
from smithtune.bindings import tool_contract
from smithtune.inference_contract import json_sha256
from smithtune.evaluation import replay as evaluation
from smithtune.providers import sagemaker as aws
from smithtune.providers.base import PipelineError
from smithtune.providers.sagemaker.artifacts import collect, package_artifact
from smithtune.providers.sagemaker.provider import submit_evaluation_job
from smithtune.providers.sagemaker.sampling import PrecomputedSampler, checkpoint_from_run
from smithtune.training import hf_sft as worker
from smithtune.training.contracts import verify_artifact
from smithtune.training.evaluation import request_sha256, request_stop, reset_stop
from tests.test_sagemaker import config, prepared
from tests.test_sagemaker_end_to_end import Cloud
from tests.test_sagemaker_worker import tiny_qwen

REPLAY = {"judge_model": "anthropic/test-judge", "concurrency": 1, "max_points_per_trajectory": None, "max_output_tokens": 4}


@pytest.fixture(autouse=True)
def clean_stop_flag():
    reset_stop()
    yield
    reset_stop()
ARCHIVE_KEY = ("smithtune-test", "jobs/sft-test/output/sft-test/output/model.tar.gz")
CHECKPOINT_PREFIX = "jobs/sft-test/checkpoints/evaluation/"


def fake_renderer():
    from tokenizers import Tokenizer
    from tokenizers.models import WordLevel
    from transformers import PreTrainedTokenizerFast

    tokenizer = PreTrainedTokenizerFast(tokenizer_object=Tokenizer(WordLevel(
        {"<unk>": 0, "hello": 1, "<|im_end|>": 2, **{f"token{i}": i for i in range(3, 32)}}, unk_token="<unk>")),
        unk_token="<unk>", eos_token="<|im_end|>", pad_token="<|im_end|>")
    return SimpleNamespace(
        tokenizer=tokenizer, prompt_tokens=lambda messages, tools=None: [1, 3, 4][:max(1, len(messages))],
        render=lambda messages, tools=None, final_target=False: [SimpleNamespace(token_ids=[1, 3, 4, 2], token_weights=[0, 1, 0, 1])],
    )


@pytest.fixture
def staged(tmp_path, monkeypatch, request):
    """Plan and submit with replay; fake the model, renderer and AWS."""
    from transformers import AutoModelForImageTextToText
    from smithtune.providers.baseten import sampling_formats

    profile = getattr(request, "param", "qwen3p5-9b")
    model_spec = prepared(tmp_path, profile)
    renderer = fake_renderer()
    monkeypatch.setattr(rendering, "load_training_renderer", lambda _: renderer)
    monkeypatch.setattr(worker, "load_training_renderer", lambda _: renderer)
    def model_factory(name, **_kwargs):
        assert name == model_spec.base_model
        assert _kwargs["revision"] == model_spec.tokenizer_revision
        model = tiny_qwen()
        model.config._name_or_path = name
        model.name_or_path = name
        return model

    monkeypatch.setattr(AutoModelForImageTextToText, "from_pretrained", model_factory)
    monkeypatch.setattr(sampling_formats, "stop_sequences", lambda renderer, spec: ["<|im_end|>"])
    remote = Cloud()
    provider = aws.SageMakerProvider(session_factory=lambda _: remote)
    instance = "ml.g7e.4xlarge" if profile == "qwen3p8-27b" else "ml.g6e.2xlarge"
    settings = aws.SageMakerSFTSettings(aws=config(instance_type=instance), max_epochs=1, batch_size=2)
    plan = provider.plan(tmp_path, "sft-test", settings, replay=REPLAY)
    assert plan["evaluation"]["cases"] == 2 and plan["evaluation"]["answers_generated_in_job"] == 4
    assert plan["evaluation"]["judge_model"] == "anthropic/test-judge"
    assert set(plan["input_sha256"]) >= {"evaluation/cases.jsonl", "evaluation/settings.json"}
    assert plan["create_training_job"]["Environment"] == {"SMITHTUNE_MAX_RUNTIME_SECONDS": "600"}
    run = tmp_path / "run"
    provider.train(tmp_path, run, "sft-test", settings, confirm=True, replay=REPLAY)
    assert (run / "input/evaluation/cases.jsonl").exists()
    return SimpleNamespace(data=tmp_path, run=run, remote=remote, provider=provider, renderer=renderer)


def finish_job(staged, output):
    archive = staged.data / "model.tar.gz"
    package_artifact(output, archive)
    staged.remote.objects[ARCHIVE_KEY] = archive.read_bytes()
    staged.remote.completed = True


def stopping_generation(monkeypatch):
    """Deterministic stop plus a well-formed parse; the parser has its own tests."""
    from smithtune.providers.baseten import sampling_formats
    from smithtune.training import inference

    monkeypatch.setattr(inference, "generate_tokens", lambda model, tokens, **k: {
        "tokens": [5, 2], "prompt_tokens": len(tokens), "output_tokens": 2, "elapsed_seconds": 0.0, "stop_reason": "stop"})
    monkeypatch.setattr(sampling_formats, "parse_completion", lambda renderer, spec, tokens, stop_reason, tools=None: {
        "role": "assistant", "content": "token5", "sampling": {"format_valid": True, "stop_reason": stop_reason}})


@pytest.mark.parametrize("staged", ["qwen3p5-9b", "qwen3p8-27b"], indirect=True)
def test_in_job_answers_feed_the_shared_replay_without_serving(staged, monkeypatch):
    stopping_generation(monkeypatch)
    output = staged.data / "model"
    result = worker.run(staged.run / "input", output, staged.data / "checkpoints", device="cpu")
    assert result["evaluation"] == {"status": "complete", "completed": 4, "total": 4}
    assert (staged.data / "checkpoints/evaluation/predictions.jsonl").exists()
    assert (output / "evaluation/predictions.jsonl").exists() and (output / "evaluation/cases.jsonl").exists()
    verify_artifact(output)
    finish_job(staged, output)
    collected = collect(staged.run, provider=staged.provider)
    assert collected["evaluation"]["status"] == "complete" and collected["training"]["status"] == "complete"
    assert _load_json(staged.run / "result.json")["best_epoch"] == 1
    model, checkpoint, artifact_dir, summary = checkpoint_from_run(staged.data, staged.run)
    assert checkpoint == "sagemaker://sft-test/adapter@epoch-1" and summary["status"] == "complete"
    sampler = PrecomputedSampler(model, checkpoint, artifact_dir)
    assert sampler.config["provider"] == "sagemaker" and sampler.config["serving_mode"] == "precomputed"
    monkeypatch.delenv("FIREWORKS_API_KEY", raising=False)
    monkeypatch.delenv("BASETEN_API_KEY", raising=False)
    monkeypatch.setenv("ANTHROPIC_API_KEY", "test-only")
    calls = []
    monkeypatch.setattr(evaluation, "calibrate_judge", lambda cases, *_: [{"actual": True, "expected": True}] * (len(evaluation._calibration_cases(cases)) * 3))
    monkeypatch.setattr(evaluation, "judge_replay_candidate", lambda case, candidate, *_: calls.append(candidate) or {"pass": True, "reason": "ok"})
    summary = evaluation.run_replay_evaluation(
        staged.data, staged.data / "replay", checkpoint, "anthropic/test-judge", base_model=model.base_model,
        max_output_tokens=4, replay_sampler=sampler, confirm=True, concurrency=1,
        training=evaluation.training_metadata(staged.run),
    )
    assert summary["serving_mode"] == "precomputed" and summary["tuned_pass_rate"] == 1
    assert len(calls) == 4 and all(candidate["sampling"]["precomputed"] for candidate in calls)
    generations = [line for line in (staged.data / "replay/generations.jsonl").read_text().splitlines() if line]
    assert len(generations) == 4
    # The CLI path uses the saved generation settings and refuses mismatched overrides.
    args = cli._parser().parse_args(["evaluate", "--provider", "sagemaker", "--data-dir", str(staged.data),
                                     "--run-dir", str(staged.run), "--max-output-tokens", "9", "--confirm"])
    args.output_dir = staged.data / "replay"
    with pytest.raises(PipelineError, match="max_output_tokens=4"):
        cli._run_sagemaker_evaluation(args)


def test_generation_failure_or_stop_never_fails_training(staged, monkeypatch):
    from smithtune.training import inference

    def fail(*_a, **_k):
        raise RuntimeError("CUDA out of memory")

    monkeypatch.setattr(inference, "generate_tokens", fail)
    output = staged.data / "model"
    result = worker.run(staged.run / "input", output, staged.data / "checkpoints", device="cpu")
    assert result["best_epoch"] == 1
    assert result["evaluation"]["status"] == "failed" and result["evaluation"]["error_kind"] == "out_of_memory"
    assert result["evaluation"]["completed"] == 0
    verify_artifact(output)
    finish_job(staged, output)
    collect(staged.run, provider=staged.provider)
    args = cli._parser().parse_args(["evaluate", "--provider", "sagemaker", "--data-dir", str(staged.data),
                                     "--run-dir", str(staged.run), "--confirm"])
    args.output_dir = staged.data / "replay"
    with pytest.raises(PipelineError, match="is failed .0 of 4 answers.*evaluate-job"):
        cli._run_sagemaker_evaluation(args)
    # A stop request ends generation after the current answer and records it as incomplete.
    monkeypatch.setattr(inference, "generate_tokens", lambda *a, **k: request_stop() or {
        "tokens": [5, 2], "prompt_tokens": 3, "output_tokens": 2, "elapsed_seconds": 0.0, "stop_reason": "stop"})
    result = worker.run(staged.run / "input", staged.data / "model2", staged.data / "checkpoints2", device="cpu")
    assert result["evaluation"] == {"status": "incomplete", "completed": 1, "total": 4, "reason": "stop_requested"}


def test_collect_prefers_more_complete_answers_from_the_checkpoint_prefix(staged, monkeypatch):
    output = staged.data / "model"
    result = worker.run(staged.run / "input", output, staged.data / "checkpoints", device="cpu")
    assert result["evaluation"]["status"] == "complete"
    predictions = (staged.data / "checkpoints/evaluation/predictions.jsonl").read_text()
    summary = (staged.data / "checkpoints/evaluation/evaluation.json").read_bytes()
    # Simulate an archive uploaded before generation finished: the archive carries 2 of 4 answers.
    partial = "".join(line + "\n" for line in predictions.splitlines()[:2])
    (output / "evaluation/predictions.jsonl").write_text(partial)
    _json_dump(output / "evaluation/evaluation.json", {"schema_version": 1, "status": "incomplete", "completed": 2, "total": 4,
                                                       "settings": {"max_new_tokens": 4, "max_cases": 50, "max_points_per_trajectory": None}})
    _json_dump(output / "result.json", {**_load_json(output / "result.json"), "evaluation": {"status": "incomplete", "completed": 2, "total": 4}})
    from smithtune.training.contracts import write_artifact_manifest
    write_artifact_manifest(output)
    finish_job(staged, output)
    staged.remote.objects[("smithtune-test", CHECKPOINT_PREFIX + "predictions.jsonl")] = predictions.encode()
    staged.remote.objects[("smithtune-test", CHECKPOINT_PREFIX + "evaluation.json")] = summary
    collected = collect(staged.run, provider=staged.provider)
    assert collected["evaluation"] == {"status": "complete", "completed": 4, "total": 4}
    assert (staged.run / "artifact/evaluation/predictions.jsonl").read_text() == predictions
    verify_artifact(staged.run / "artifact")
    assert _load_json(staged.run / "result.json")["evaluation"]["status"] == "complete"


@pytest.mark.parametrize("legacy", [False, True])
def test_evaluation_only_job_resumes_the_run_checkpoint_prefix(staged, monkeypatch, legacy):
    output = staged.data / "model"
    worker.run(staged.run / "input", output, staged.data / "checkpoints", device="cpu")
    finish_job(staged, output)
    collect(staged.run, provider=staged.provider)
    with pytest.raises(PipelineError, match="--confirm"):
        submit_evaluation_job(staged.run, confirm=False, provider=staged.provider)
    receipt = submit_evaluation_job(staged.run, confirm=True, provider=staged.provider)
    job_dir = staged.run / "evaluation-jobs" / receipt["job_name"]
    request = staged.remote.calls[-1][1]
    assert staged.remote.calls[-1][0] == "create"
    assert request["CheckpointConfig"]["S3Uri"] == "s3://smithtune-test/jobs/sft-test/checkpoints"
    assert request["Environment"]["SMITHTUNE_WORKER_COMMAND"] == "evaluate"
    assert request["InputDataConfig"][0]["DataSource"]["S3DataSource"]["S3Uri"].endswith(f"/{receipt['job_name']}/input/")
    assert staged.provider.status(job_dir)["job_name"] == receipt["job_name"]
    verify_artifact(job_dir / "input/export")
    # The staged export and the restored checkpoint prefix let the worker finish without training.
    checkpoints = staged.data / "resumed-checkpoints"
    (checkpoints / "evaluation").mkdir(parents=True)
    lines = (staged.data / "checkpoints/evaluation/predictions.jsonl").read_text().splitlines()
    if legacy:
        cases = {case["id"]: case for case in map(json.loads, (output / "evaluation/cases.jsonl").read_text().splitlines())}
        records = [json.loads(line) for line in lines]
        for record in records:
            record["schema_version"] = 1
            record["request_sha256"] = json_sha256({"messages": cases[record["case_id"]]["messages"],
                                                    "variant": record["variant"], "max_new_tokens": 4})
        lines = [json.dumps(record) for record in records]
    (checkpoints / "evaluation/predictions.jsonl").write_text("\n".join(lines[:3]) + "\n")
    result = worker.run_evaluation_only(job_dir / "input", staged.data / "model-eval", checkpoints, device="cpu")
    assert result["evaluation"] == {"status": "complete", "completed": 4, "total": 4}
    assert result["evaluation_job"]["source_run_id"] == "sft-test"
    verify_artifact(staged.data / "model-eval")
    assert (staged.data / "model-eval/adapter/adapter_model.safetensors").read_bytes() == (output / "adapter/adapter_model.safetensors").read_bytes()


def test_precomputed_sampler_serves_only_saved_answers(tmp_path):
    artifact = tmp_path / "artifact"
    (artifact / "evaluation").mkdir(parents=True)
    messages = [{"role": "user", "content": "hello"}]
    _jsonl_dump(artifact / "evaluation/cases.jsonl", [{"id": "c1", "messages": messages, "tools": []}])
    records = [
        {"schema_version": 2, "case_id": "c1", "variant": "tuned", "request_sha256": request_sha256(messages, "tuned", 8),
         "candidate": {"role": "assistant", "content": "tuned answer", "sampling": {"format_valid": True}},
         "prompt_tokens": 3, "output_tokens": 2, "stop_reason": "stop"},
        {"schema_version": 2, "case_id": "c1", "variant": "base", "request_sha256": request_sha256(messages, "base", 8),
         "candidate": None, "skipped": "prompt plus output budget exceeds the model context", "prompt_tokens": 3},
    ]
    (artifact / "evaluation/predictions.jsonl").write_text("".join(json.dumps(r) + "\n" for r in records))
    _json_dump(artifact / "evaluation/evaluation.json", {"schema_version": 1, "status": "complete", "completed": 2, "total": 2,
                                                         "settings": {"max_new_tokens": 8, "max_cases": 50, "max_points_per_trajectory": None}})
    model = aws.MODEL_SPECS["qwen3p5-9b"]
    sampler = PrecomputedSampler(model, "sagemaker://run/adapter@epoch-2", artifact)
    with sampler as route:
        assert route == "sagemaker://run/adapter@epoch-2"
    tuned = sampler.generate("sagemaker://run/adapter@epoch-2", messages, 8)
    assert tuned["content"] == "tuned answer" and tuned["sampling"]["checkpoint"] == "sagemaker://run/adapter@epoch-2"
    base = sampler.generate(model.base_model, messages, 8)
    assert base["sampling"]["format_valid"] is False and base["sampling"]["skipped"]
    for arguments, match in (
        (("other", messages, 8), "only its checkpoint"),
        ((model.base_model, messages, 9), "output budget differs"),
        ((model.base_model, [{"role": "user", "content": "bye"}], 8), "no saved answer"),
    ):
        with pytest.raises(PipelineError, match=match):
            sampler.generate(*arguments)
    with pytest.raises(PipelineError, match="JSON mode"):
        sampler.generate(model.base_model, messages, 8, True)


@pytest.mark.parametrize("legacy", [False, True])
def test_precomputed_sampler_keeps_identical_messages_with_different_tools_separate(tmp_path, monkeypatch, legacy):
    from tests.test_open_training_evaluation import Model, SPEC, _stop_sequences, fakes, renderer
    from smithtune.training.evaluation import EvaluationSettings, generate_predictions, write_evaluation_summary

    _stop_sequences(monkeypatch)
    artifact = tmp_path / "artifact"
    output = artifact / "evaluation"
    output.mkdir(parents=True)
    messages = [{"role": "user", "content": "lookup"}]
    cases = [{"id": name, "messages": messages, "tools": [{"type": "function", "function": {
        "name": name, "parameters": {"type": "object", "properties": {}}}}]} for name in ("search", "fetch")]
    model = Model()
    generate, _ = fakes(model)

    def parse(_renderer, _spec, _tokens, _reason, *, tools):
        return {"role": "assistant", "content": tools[0]["function"]["name"]}

    settings = EvaluationSettings(max_new_tokens=4, max_cases=10)
    status = generate_predictions(model, renderer(), SPEC, cases, settings, device="cpu",
                                  output_path=output / "predictions.jsonl", generate=generate, parse=parse)
    write_evaluation_summary(output / "evaluation.json", status, settings)
    _jsonl_dump(output / "cases.jsonl", cases)
    if legacy:
        records = [json.loads(line) for line in (output / "predictions.jsonl").read_text().splitlines()]
        for record in records:
            record["schema_version"] = 1
            record["request_sha256"] = json_sha256({"messages": messages, "variant": record["variant"], "max_new_tokens": 4})
        _jsonl_dump(output / "predictions.jsonl", records)
    spec = aws.MODEL_SPECS["qwen3p5-9b"]
    sampler = PrecomputedSampler(spec, "sagemaker://run/adapter@epoch-2", artifact)
    for case in cases:
        for route in (spec.base_model, sampler.checkpoint):
            answer = sampler.generate(route, messages, 4, request_contract=tool_contract(case["tools"]))
            assert answer["content"] == case["id"]
    with pytest.raises(PipelineError, match="no saved answer"):
        sampler.generate(spec.base_model, messages, 4)


@pytest.mark.parametrize("same_answer", [False, True])
def test_precomputed_sampler_does_not_overwrite_conflicting_requests(tmp_path, same_answer):
    artifact = tmp_path / "artifact"
    output = artifact / "evaluation"
    output.mkdir(parents=True)
    messages = [{"role": "user", "content": "same request"}]
    cases = [{"id": name, "messages": messages, "tools": []} for name in ("a", "b")]
    _jsonl_dump(output / "cases.jsonl", cases)
    _jsonl_dump(output / "predictions.jsonl", [
        {"schema_version": 2, "case_id": case["id"], "variant": "base", "request_sha256": request_sha256(messages, "base", 8),
         "candidate": {"role": "assistant", "content": "same" if same_answer else case["id"]}} for case in cases])
    _json_dump(output / "evaluation.json", {"schema_version": 1, "status": "incomplete", "completed": 2, "total": 4,
                                           "settings": {"max_new_tokens": 8, "max_cases": 50, "max_points_per_trajectory": None}})
    model = aws.MODEL_SPECS["qwen3p5-9b"]
    if same_answer:
        sampler = PrecomputedSampler(model, "sagemaker://run/adapter@epoch-2", artifact)
        assert sampler.generate(model.base_model, messages, 8)["content"] == "same"
    else:
        with pytest.raises(PipelineError, match="conflicting answers"):
            PrecomputedSampler(model, "sagemaker://run/adapter@epoch-2", artifact)


def test_new_bundles_answer_from_token_requests_and_are_parsed_after_collection(staged, monkeypatch):
    from smithtune.artifacts import _load_jsonl
    from smithtune.providers.baseten import sampling_formats
    from smithtune.training import inference

    requests = _load_jsonl(staged.run / "input/evaluation/requests.jsonl")
    cases = _load_jsonl(staged.run / "input/evaluation/cases.jsonl")
    assert [item["id"] for item in requests] == [case["id"] for case in cases]
    assert all(item["stop_token_ids"] == [2] and item["max_new_tokens"] == 4 and item["prompt_ids"] for item in requests)
    assert "evaluation/requests.jsonl" in _load_json(staged.run / "input/bundle.json")["files"]
    monkeypatch.setattr(inference, "generate_tokens", lambda model, tokens, **k: {
        "tokens": [5, 2], "prompt_tokens": len(tokens), "output_tokens": 2, "elapsed_seconds": 0.0, "stop_reason": "stop"})

    def no_parse(*_args, **_kwargs):
        raise AssertionError("the job must not parse answers for a bundle with requests")

    monkeypatch.setattr(sampling_formats, "parse_completion", no_parse)
    # The formatter is unavailable for prompts and parsing inside the job.
    monkeypatch.setattr(staged.renderer, "prompt_tokens", no_parse)
    output = staged.data / "model"
    result = worker.run(staged.run / "input", output, staged.data / "checkpoints", device="cpu")
    assert result["evaluation"] == {"status": "complete", "completed": 4, "total": 4}
    records = _load_jsonl(output / "evaluation/predictions.jsonl")
    assert all(record["schema_version"] == 3 and record["output_ids"] == [5, 2] and "candidate" not in record for record in records)
    finish_job(staged, output)
    collect(staged.run, provider=staged.provider)
    model, checkpoint, artifact_dir, _summary = checkpoint_from_run(staged.data, staged.run)
    sampler = PrecomputedSampler(model, checkpoint, artifact_dir)
    parsed = []

    def parse(renderer, spec, tokens, stop_reason, tools=None):
        parsed.append((tokens, stop_reason, tools))
        return {"role": "assistant", "content": "token5", "sampling": {"format_valid": True, "stop_reason": stop_reason}}

    monkeypatch.setattr(sampling_formats, "parse_completion", parse)
    case = cases[0]
    contract = tool_contract(case["tools"]) if case.get("tools") else None
    answer = sampler.generate(checkpoint, case["messages"], 4, request_contract=contract)
    assert answer["content"] == "token5" and answer["sampling"]["precomputed"] and answer["sampling"]["output_tokens"] == 2
    assert parsed[0][:2] == ([5, 2], "stop")
    assert sampler.generate(model.base_model, case["messages"], 4, request_contract=contract)["sampling"]["checkpoint"] is None


def test_bundle_without_requests_is_rendered_and_parsed_in_the_job_as_before(staged, monkeypatch):
    from smithtune.artifacts import _load_jsonl

    stopping_generation(monkeypatch)
    bundle_path = staged.run / "input/bundle.json"
    bundle = _load_json(bundle_path)
    del bundle["files"]["evaluation/requests.jsonl"]
    _json_dump(bundle_path, bundle)
    (staged.run / "input/evaluation/requests.jsonl").unlink()
    output = staged.data / "model"
    result = worker.run(staged.run / "input", output, staged.data / "checkpoints", device="cpu")
    assert result["evaluation"] == {"status": "complete", "completed": 4, "total": 4}
    records = _load_jsonl(output / "evaluation/predictions.jsonl")
    assert all(record["schema_version"] == 2 and record["candidate"]["content"] == "token5" for record in records)


def test_evaluation_refuses_to_publish_when_the_adapter_shows_no_effect_or_parity_failed(staged, monkeypatch):
    from smithtune.providers.sagemaker.sampling import require_comparable_adapter
    from smithtune.training.contracts import write_artifact_manifest

    stopping_generation(monkeypatch)
    output = staged.data / "model"
    worker.run(staged.run / "input", output, staged.data / "checkpoints", device="cpu")
    finish_job(staged, output)
    collected = collect(staged.run, provider=staged.provider)
    heldout = collected["training"]["heldout"]
    assert heldout["base_loss"] != heldout["tuned_loss"] and heldout["tokens"] > 0
    artifact = staged.run / "artifact"
    require_comparable_adapter(artifact)
    original = _load_json(artifact / "result.json")
    args = cli._parser().parse_args(["evaluate", "--provider", "sagemaker", "--data-dir", str(staged.data),
                                     "--run-dir", str(staged.run), "--confirm"])
    args.output_dir = staged.data / "replay"

    def rewrite(result):
        _json_dump(artifact / "result.json", result)
        write_artifact_manifest(artifact)

    rewrite(original | {"heldout": heldout | {"tuned_loss": heldout["base_loss"]}})
    with pytest.raises(PipelineError, match="same held-out loss as the base model"):
        cli._run_sagemaker_evaluation(args)
    rewrite(original | {"parity": {"status": "failed"}})
    with pytest.raises(PipelineError, match="did not reproduce the trainer"):
        cli._run_sagemaker_evaluation(args)
    # Exports from before these fields existed are compared as they always were.
    rewrite({key: value for key, value in original.items() if key not in ("engine", "heldout", "parity")} | {"schema_version": 1})
    require_comparable_adapter(artifact)
