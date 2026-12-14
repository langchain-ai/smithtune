"""Tiny, randomly initialized CPU models; no downloads or paid training."""

from copy import deepcopy
from types import SimpleNamespace

import pytest

from smithtune.providers.base import CommonSFTSettings, PipelineError
from smithtune.training.hf_sft import Example, _loss, configure_lora, train_loop

torch = pytest.importorskip("torch")
peft = pytest.importorskip("peft")
transformers = pytest.importorskip("transformers")


def tiny_qwen(*, layer_types=None, max_position_embeddings=64):
    torch.manual_seed(42)
    layer_types = layer_types or ["linear_attention", "full_attention"]
    config = transformers.Qwen3_5Config(
        text_config={
            "vocab_size": 32, "hidden_size": 16, "intermediate_size": 32,
            "num_hidden_layers": len(layer_types), "num_attention_heads": 2, "num_key_value_heads": 2,
            "head_dim": 8, "max_position_embeddings": max_position_embeddings, "layer_types": layer_types,
            "linear_key_head_dim": 8, "linear_value_head_dim": 8,
            "linear_num_key_heads": 2, "linear_num_value_heads": 2,
            "rope_parameters": {"rope_type": "default", "rope_theta": 10000, "partial_rotary_factor": 1.0, "mrope_section": [1, 1, 2]},
        },
        vision_config={"depth": 1, "hidden_size": 16, "intermediate_size": 32, "num_heads": 2,
                       "out_hidden_size": 16, "num_position_embeddings": 16},
        image_token_id=28, video_token_id=29, vision_start_token_id=30, vision_end_token_id=31,
    )
    config._attn_implementation = "eager"
    return transformers.Qwen3_5ForConditionalGeneration(config)


def test_real_qwen_peft_cpu_smoke_updates_only_adapters_and_roundtrips(tmp_path):
    base = tiny_qwen()
    initial = deepcopy(base)
    model = configure_lora(base, 2)
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    frozen = {name: value.detach().clone() for name, value in model.named_parameters() if not value.requires_grad}
    adapters = {name: value.detach().clone() for name, value in model.named_parameters() if value.requires_grad}
    item = Example([1, 2, 3, 4, 5], [-100, -100, 3, -100, 5])
    settings = CommonSFTSettings(max_epochs=3, early_stopping_patience=3, learning_rate=0.01, batch_size=2)
    records = []
    result = train_loop(model, [[item], [item], [item]], [[item]], settings, device="cpu",
                        on_epoch=lambda record, state: records.append((record, state)))
    assert result["optimizer_steps"] == 6  # includes the final partial batch
    assert result["epochs"][-1]["validation_loss"] < result["epochs"][0]["validation_loss"]
    assert all(torch.equal(value, frozen[name]) for name, value in model.named_parameters() if name in frozen)
    assert any(not torch.equal(value, adapters[name]) for name, value in model.named_parameters() if name in adapters)
    assert all("lora_" in name and "language_model" in name for name in adapters)
    assert records[-1][1]["optimizer"]["state"]
    model.save_pretrained(tmp_path / "adapter", safe_serialization=True)
    reloaded = peft.PeftModel.from_pretrained(initial, tmp_path / "adapter")
    model.eval()
    reloaded.eval()
    with torch.no_grad():
        torch.testing.assert_close(_loss(model, item, "cpu"), _loss(reloaded, item, "cpu"))


def test_loss_masks_and_causal_shift_match_manual_cross_entropy():
    model = configure_lora(tiny_qwen(), 2).eval()
    item = Example([1, 2, 3, 4, 5], [-100, -100, 3, -100, 5])
    with torch.no_grad():
        ids = torch.tensor([item.input_ids])
        logits = model(input_ids=ids, attention_mask=torch.ones_like(ids), use_cache=False).logits
        manual = torch.nn.functional.cross_entropy(logits[0, [1, 3]].float(), torch.tensor([3, 5]))
        torch.testing.assert_close(_loss(model, item, "cpu"), manual)


def test_bf16_sdpa_checkpointed_training_matches_gpu_recipe_without_downloads():
    # Linear attention after a trainable attention layer must also backpropagate;
    # test multiple 64-token fallback chunks rather than only a tiny first chunk.
    base = tiny_qwen(layer_types=["full_attention", "linear_attention", "full_attention"],
                     max_position_embeddings=512).to(dtype=torch.bfloat16)
    base.set_attn_implementation("sdpa")
    model = configure_lora(base, 2)
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    tokens = [index % 15 + 1 for index in range(437)]
    item = Example(tokens, [-100, *tokens[1:]])
    result = train_loop(model, [[item]], [[item]], CommonSFTSettings(max_epochs=1, batch_size=1), device="cpu")
    assert result["optimizer_steps"] == 1
    assert torch.isfinite(torch.tensor(result["best_validation_loss"]))


@pytest.mark.parametrize(("message", "kind"), [
    ("Cannot copy out of meta tensor", "unmaterialized_model_tensor"),
    ("Failed to find C compiler", "runtime_compiler_required"),
])
def test_worker_failure_diagnostics_keep_exception_text_and_locals_private(tmp_path, monkeypatch, capsys, message, kind):
    import smithtune.training.hf_sft as worker

    marker = "PRIVATE_TRAINING_CONTENT"

    def fail(*args, **kwargs):
        worker.report_stage("moving_model")
        raise RuntimeError(f"{message}; {marker}")

    monkeypatch.setattr(worker, "run", fail)
    monkeypatch.setattr(worker, "gpu_diagnostics", lambda: {"cuda_available": True})
    monkeypatch.setenv("SM_OUTPUT_DATA_DIR", str(tmp_path / "output/data"))
    with pytest.raises(SystemExit) as caught:
        from smithtune.providers.sagemaker.worker import main
        main(["train"])
    assert caught.value.code == 1
    diagnostic = (tmp_path / "output/data/worker-failure.json").read_text()
    failure = (tmp_path / "output/failure").read_text()
    logs = capsys.readouterr()
    assert marker not in diagnostic + failure + logs.out + logs.err
    assert kind in diagnostic
    assert "moving_model" in failure


def test_gpu_inspection_failure_does_not_leak_runtime_error(monkeypatch):
    from smithtune.training.hf_sft import gpu_diagnostics

    def fail():
        raise RuntimeError("PRIVATE_DRIVER_DETAILS")

    monkeypatch.setattr(torch.cuda, "is_available", fail)
    assert gpu_diagnostics() == {"inspection_error_type": "RuntimeError"}


class ScalarModel(torch.nn.Module):
    """Analytic mean token loss to observe gradient accumulation exactly."""

    def __init__(self):
        super().__init__()
        self.value = torch.nn.Parameter(torch.tensor(0.1))

    def forward(self, input_ids, labels, **kwargs):
        selected = labels[:, 1:]
        targets = selected[selected != -100].float() / 100
        return SimpleNamespace(loss=((self.value - targets) ** 2).mean())


def test_gradient_accumulation_weights_active_tokens_including_partial_batch(monkeypatch):
    actual = []
    original_step = torch.optim.AdamW.step

    def step(optimizer, *args, **kwargs):
        actual.append(optimizer.param_groups[0]["params"][0].grad.clone())
        return original_step(optimizer, *args, **kwargs)

    monkeypatch.setattr(torch.optim.AdamW, "step", step)
    rows = [
        [Example([1, 20, 30], [-100, 20, 30])],
        [Example([1, 40, 50], [-100, -100, 50])],
    ]
    model = ScalarModel()
    train_loop(model, rows, rows, CommonSFTSettings(max_epochs=1, batch_size=8), device="cpu")
    # 2 * (0.1 - mean(0.2, 0.3, 0.5)); not the mean of two example losses.
    torch.testing.assert_close(actual[0], torch.tensor(-0.46666667))


def test_best_checkpoint_is_independent_of_early_stopping_min_delta(monkeypatch):
    import smithtune.training.hf_sft as worker
    model = ScalarModel()
    values = iter([1.0, 0.95, 0.96])

    def loss(model, example, device):
        return model.value.square() if model.training else torch.tensor(next(values))

    monkeypatch.setattr(worker, "_loss", loss)
    rows = [[Example([1, 2], [-100, 2])]]
    result = train_loop(model, rows, rows, CommonSFTSettings(
        max_epochs=5, early_stopping_min_delta=0.1, early_stopping_patience=2,
    ), device="cpu")
    assert result["best_epoch"] == 2
    assert len(result["epochs"]) == 3


def test_staged_bundle_to_best_adapter_artifact_on_cpu(tmp_path, monkeypatch):
    import smithtune.training.hf_sft as worker
    from smithtune.artifacts import _load_json
    from smithtune.providers import sagemaker
    from tests.test_sagemaker import FakeAWS, config, prepared

    prepared(tmp_path)
    remote = FakeAWS()
    # The fake tokenizer only saves itself; the reference loop needs no real tokenizer.
    settings = sagemaker.SageMakerSFTSettings(aws=config(), max_epochs=2, batch_size=1, learning_rate=0.01, trainer_backend="torch")
    sagemaker.SageMakerProvider(session_factory=lambda _: remote).train(
        tmp_path, tmp_path / "run", "sft-test", settings, confirm=True,
    )
    calls = []

    def load_model(name, **kwargs):
        calls.append((name, kwargs))
        return tiny_qwen()

    monkeypatch.setattr(transformers.AutoModelForImageTextToText, "from_pretrained", load_model)

    class Tokenizer:
        def save_pretrained(self, path):
            path.mkdir()
            (path / "tokenizer_config.json").write_text('{}')

    renderer = SimpleNamespace(
        tokenizer=Tokenizer(),
        render=lambda messages, tools=None, final_target=False: [SimpleNamespace(token_ids=[1, 2, 3, 4], token_weights=[0, 1, 0, 1])],
    )
    monkeypatch.setattr(worker, "load_training_renderer", lambda _: renderer)
    result = worker.run(tmp_path / "run/input", tmp_path / "model", tmp_path / "checkpoints", device="cpu")
    assert calls[0][0] == "Qwen/Qwen3.5-9B"
    assert calls[0][1]["revision"] == sagemaker.MODEL_SPECS["qwen3p5-9b"].tokenizer_revision
    assert result["artifact_type"] == "peft_lora_adapter"
    assert result["max_sequence_tokens"] == 4
    for epoch in (1, 2):
        folder = tmp_path / f"checkpoints/epoch-{epoch}"
        assert (folder / "complete.json").exists()
        state = torch.load(folder / "training-state.pt", map_location="cpu", weights_only=True)
        assert state["completed_epoch"] == epoch
        assert state["optimizer"]["state"]
    selected = tmp_path / f"checkpoints/epoch-{result['best_epoch']}/adapter/adapter_model.safetensors"
    assert selected.read_bytes() == (tmp_path / "model/adapter/adapter_model.safetensors").read_bytes()
    assert _load_json(tmp_path / "model/result.json")["bundle"]["files"]


def test_bundle_device_and_pinned_test_profile_weights_drive_a_cpu_run(tmp_path, monkeypatch):
    import smithtune.training.hf_sft as worker
    from smithtune.providers import sagemaker
    from smithtune.training.contracts import MODEL_REVISIONS
    from tests.test_sagemaker import FakeAWS, config, prepared

    prepared(tmp_path, profile="qwen3p5-0p8b-test")
    settings = sagemaker.SageMakerSFTSettings(aws=config(instance_type="ml.m5.xlarge", hourly_rate_usd=0.23),
                                              max_epochs=1, batch_size=1, device="cpu", trainer_backend="torch")
    with pytest.raises(PipelineError, match="device must match"):
        sagemaker.SageMakerSFTSettings(aws=config(), device="cpu").validate()
    sagemaker.SageMakerProvider(session_factory=lambda _: FakeAWS()).train(
        tmp_path, tmp_path / "run", "cpu-test", settings, confirm=True,
    )
    calls = []

    def load_model(name, **kwargs):
        calls.append((name, kwargs))
        return tiny_qwen()

    monkeypatch.setattr(transformers.AutoModelForImageTextToText, "from_pretrained", load_model)

    class Tokenizer:
        def save_pretrained(self, path):
            path.mkdir()
            (path / "tokenizer_config.json").write_text('{}')

    renderer = SimpleNamespace(
        tokenizer=Tokenizer(),
        render=lambda messages, tools=None, final_target=False: [SimpleNamespace(token_ids=[1, 2, 3, 4], token_weights=[0, 1, 0, 1])],
    )
    monkeypatch.setattr(worker, "load_training_renderer", lambda _: renderer)
    # No explicit device: the bundle planned for a CPU instance decides.
    result = worker.run(tmp_path / "run/input", tmp_path / "model", tmp_path / "checkpoints")
    assert calls[0][0] == "Qwen/Qwen3.5-0.8B"
    assert calls[0][1]["revision"] == MODEL_REVISIONS["qwen3p5-0p8b-test"] != MODEL_REVISIONS["qwen3p5-9b"]
    assert calls[0][1]["dtype"] == torch.float32
    assert result["base_model_revision"] == MODEL_REVISIONS["qwen3p5-0p8b-test"]
    assert result["bundle"]["settings"]["device"] == "cpu"
    assert result["peak_cuda_memory_bytes"] == 0


def _run_worker(tmp_path, monkeypatch, *, input_dir, name):
    import smithtune.training.hf_sft as worker

    def load_model(name, **_kwargs):
        model = tiny_qwen()
        model.config._name_or_path = name  # recorded in the adapter config, which collection checks
        model.name_or_path = name
        return model

    monkeypatch.setattr(transformers.AutoModelForImageTextToText, "from_pretrained", load_model)

    class Tokenizer:
        def save_pretrained(self, path):
            path.mkdir()
            (path / "tokenizer_config.json").write_text("{}")

    def render(messages, tools=None, final_target=False):
        raise AssertionError("a version-2 bundle must not be rendered in the worker")

    monkeypatch.setattr(worker, "load_training_renderer", lambda _: SimpleNamespace(tokenizer=Tokenizer(), render=render))
    return worker.run(input_dir, tmp_path / f"model-{name}", tmp_path / f"checkpoints-{name}", device="cpu")


@pytest.mark.parametrize(("single_pass", "sequences", "tokens"), [(True, 1, 8), (False, 2, 12)])
def test_worker_trains_from_token_files_once_per_conversation_or_per_target(tmp_path, monkeypatch, single_pass, sequences, tokens):
    from smithtune.providers import sagemaker
    from tests.test_sagemaker import FakeAWS, config, nested_renderer, prepared, write_token_cache

    model = prepared(tmp_path)
    write_token_cache(tmp_path, model, renderer=nested_renderer())
    settings = sagemaker.SageMakerSFTSettings(aws=config(), max_epochs=1, batch_size=1, learning_rate=0.01,
                                              trainer_backend="torch", single_pass=single_pass)
    sagemaker.SageMakerProvider(session_factory=lambda _: FakeAWS()).train(tmp_path, tmp_path / "run", "sft-test", settings, confirm=True)
    result = _run_worker(tmp_path, monkeypatch, input_dir=tmp_path / "run/input", name="tokens")
    assert result["training_examples"] == {
        "source": "token_files", "single_pass": single_pass, "train_sequences": sequences,
        "validation_sequences": sequences, "train_tokens": tokens}
    assert result["max_sequence_tokens"] == 8
    # Both modes score the same two answer tokens; only how often the history is processed differs.
    assert result["epochs"][0]["train_target_tokens"] == result["epochs"][0]["validation_target_tokens"] == 2
    assert result["optimizer_steps"] == sequences


def test_version_one_bundle_is_still_rendered_by_the_worker(tmp_path, monkeypatch):
    import shutil

    import smithtune.training.hf_sft as worker
    from smithtune.artifacts import _json_dump, _load_json
    from smithtune.providers import sagemaker
    from tests.test_sagemaker import FakeAWS, config, prepared

    prepared(tmp_path)
    settings = sagemaker.SageMakerSFTSettings(aws=config(), max_epochs=1, batch_size=1, trainer_backend="torch")
    sagemaker.SageMakerProvider(session_factory=lambda _: FakeAWS()).train(tmp_path, tmp_path / "run", "sft-test", settings, confirm=True)
    bundle_path = tmp_path / "run/input/bundle.json"
    bundle = _load_json(bundle_path)
    # What an October run directory holds: no token files and no single-pass setting.
    shutil.rmtree(tmp_path / "run/input/tokens")
    bundle["schema_version"] = 1
    bundle["files"] = {name: digest for name, digest in bundle["files"].items() if not name.startswith("tokens/")}
    del bundle["settings"]["single_pass"]
    _json_dump(bundle_path, bundle)
    monkeypatch.setattr(transformers.AutoModelForImageTextToText, "from_pretrained", lambda *_args, **_kwargs: tiny_qwen())

    class Tokenizer:
        def save_pretrained(self, path):
            path.mkdir()
            (path / "tokenizer_config.json").write_text("{}")

    renderer = SimpleNamespace(tokenizer=Tokenizer(), render=lambda messages, tools=None, final_target=False: [
        SimpleNamespace(token_ids=[1, 2, 3, 4, 5], token_weights=[0, 1, 0, 1, 1])])
    monkeypatch.setattr(worker, "load_training_renderer", lambda _: renderer)
    result = worker.run(tmp_path / "run/input", tmp_path / "model", tmp_path / "checkpoints", device="cpu")
    assert result["training_examples"]["source"] == "rendered_in_worker"
    assert result["training_examples"]["single_pass"] is False
    assert result["max_sequence_tokens"] == 5


def test_result_records_engine_throughput_and_base_versus_tuned_heldout_loss(tmp_path, monkeypatch):
    import math

    from smithtune.artifacts import _json_dump, _load_json
    from smithtune.providers import sagemaker
    from smithtune.training.contracts import read_result, verify_artifact, write_artifact_manifest
    from tests.test_sagemaker import FakeAWS, config, nested_renderer, prepared, write_token_cache

    model = prepared(tmp_path)
    write_token_cache(tmp_path, model, renderer=nested_renderer())
    settings = sagemaker.SageMakerSFTSettings(aws=config(), max_epochs=2, batch_size=1, learning_rate=0.05, trainer_backend="torch")
    sagemaker.SageMakerProvider(session_factory=lambda _: FakeAWS()).train(tmp_path, tmp_path / "run", "sft-test", settings, confirm=True)
    result = _run_worker(tmp_path, monkeypatch, input_dir=tmp_path / "run/input", name="v2")
    assert result["schema_version"] == 2 and result["engine"] == {"name": "hf-peft", "contract": 2}
    assert result["parity"] == {"status": "same_engine"}
    heldout = result["heldout"]
    assert heldout["split"] == "validation" and heldout["tokens"] == result["epochs"][0]["validation_target_tokens"] == 2
    assert heldout["tuned_loss"] == result["best_validation_loss"]
    assert math.isfinite(heldout["base_loss"]) and heldout["base_loss"] != heldout["tuned_loss"]
    assert all(record["train_seconds"] >= 0 and record["validation_seconds"] >= 0 for record in result["epochs"])
    # The export on disk is what collection verifies.
    exported = tmp_path / "model-v2"
    verified, _spec = verify_artifact(exported)
    assert verified["heldout"] == heldout

    def rewrite(**changes):
        _json_dump(exported / "result.json", {key: value for key, value in (verified | changes).items() if value is not None})
        write_artifact_manifest(exported)

    for changes in ({"engine": {"name": "miles", "contract": 2}}, {"engine": None}, {"heldout": None}, {"parity": {"status": "unknown"}},
                    {"heldout": heldout | {"base_loss": float("nan")}}, {"heldout": heldout | {"tuned_loss": True}}):
        rewrite(**changes)
        with pytest.raises(PipelineError, match="version-2 export needs"):
            read_result(exported)
    # A version-1 export has none of these fields and still verifies.
    rewrite(schema_version=1, engine=None, heldout=None, parity=None)
    assert verify_artifact(exported)[0]["schema_version"] == 1
    assert "heldout" not in _load_json(exported / "result.json")


def test_no_epoch_starts_that_cannot_finish_before_the_deadline(monkeypatch):
    import smithtune.training.hf_sft as worker

    rows = [[Example([1, 20, 30], [-100, 20, 30])]]
    settings = CommonSFTSettings(max_epochs=4, batch_size=1)
    assert len(train_loop(ScalarModel(), rows, rows, settings, device="cpu")["epochs"]) == 4
    assert "stopped_early" not in train_loop(ScalarModel(), rows, rows, settings, device="cpu", deadline=1e18)
    # Each epoch appears to take 100 s on this clock; 250 s remain when training starts.
    ticks = iter(range(0, 10_000, 50))
    monkeypatch.setattr(worker.time, "monotonic", lambda: float(next(ticks)))
    result = train_loop(ScalarModel(), rows, rows, settings, device="cpu", deadline=250.0)
    assert result["stopped_early"] == "time_budget" and 1 <= len(result["epochs"]) < 4
    assert result["best_epoch"] >= 1
    # The last permitted epoch is never cut short by the check.
    ticks = iter(range(0, 10_000, 50))
    assert "stopped_early" not in train_loop(ScalarModel(), rows, rows, CommonSFTSettings(max_epochs=1, batch_size=1),
                                             device="cpu", deadline=1.0)


def test_qwen38_worker_rejects_different_architecture(monkeypatch):
    from smithtune.providers.sagemaker import MODEL_SPECS
    from smithtune.training.hf_sft import load_base_model

    wrong = SimpleNamespace(config=SimpleNamespace(model_type="other"))
    monkeypatch.setattr(transformers.AutoModelForImageTextToText, "from_pretrained", lambda *a, **k: wrong)
    with pytest.raises(PipelineError, match="architecture"):
        load_base_model(MODEL_SPECS["qwen3p8-27b"], "cpu")


def test_qwen38_pinned_decoder_without_allocating_weights():
    import os

    if os.environ.get("SMITHTUNE_TOKENIZER_TESTS") != "1":
        pytest.skip("requires pinned Qwen config")
    from smithtune.training.engines import resolve_recipe

    recipe = resolve_recipe("qwen3p8-27b")
    config = transformers.AutoConfig.from_pretrained(recipe.model.base_model, revision=recipe.weight_revision)
    assert config.model_type == recipe.decoder.model_type
    with torch.device("meta"):
        model = transformers.AutoModelForImageTextToText.from_config(config, attn_implementation="sdpa")
        size = sum(p.numel() for p in model.parameters()) * 2 / 2**30
        assert recipe.bf16_weight_gib <= size < recipe.bf16_weight_gib + 0.01
        for targets, count in (("attention", 64), ("all-linear", 496)):
            modules = [name for name, _ in model.named_modules() if recipe.decoder.module_scope in name
                       and name.rsplit(".", 1)[-1] in recipe.decoder.target_sets[targets]]
            assert len(modules) == count
        adapted = configure_lora(model, 8, decoder=recipe.decoder)
        assert sum(p.numel() for p in adapted.parameters() if p.requires_grad) == 5_242_880


@pytest.mark.parametrize("name", [
    "lfm2p5-350m", "lfm2p5-1p2b-instruct", "llama3p2-1b-instruct", "llama3p2-3b-instruct", "ministral3-3b-instruct",
])
def test_small_cpu_job_reload_and_replay(tmp_path, name, monkeypatch):
    from transformers import AutoModelForCausalLM, AutoModelForImageTextToText
    from smithtune import rendering
    from smithtune.providers import sagemaker
    from smithtune.training import hf_sft
    from smithtune.training.contracts import verify_artifact
    from tests.test_sagemaker import prepared, config, FakeAWS
    from tests.test_sagemaker_evaluation import REPLAY, fake_renderer

    from tests.test_sagemaker_instruct import tiny_model
    from tests.test_sagemaker_lfm import tiny_lfm
    from smithtune.training.engines import resolve_recipe
    from smithtune.providers.baseten.sampling_formats import stop_sequences

    spec = prepared(tmp_path, name)
    renderer = fake_renderer(stop_sequences(None, spec)[0])
    monkeypatch.setattr(rendering, "load_training_renderer", lambda _: renderer)
    monkeypatch.setattr(hf_sft, "load_training_renderer", lambda _: renderer)
    calls = []

    def load(repo, **kwargs):
        calls.append((repo, kwargs["revision"]))
        model = tiny_lfm() if name.startswith("lfm") else tiny_model(name)
        model.config._name_or_path = model.name_or_path = repo
        return model

    loader = AutoModelForCausalLM if resolve_recipe(name).decoder.causal_lm else AutoModelForImageTextToText
    monkeypatch.setattr(loader, "from_pretrained", load)
    provider = sagemaker.SageMakerProvider(session_factory=lambda _: FakeAWS())
    settings = sagemaker.SageMakerSFTSettings(aws=config(instance_type="ml.m5.2xlarge"), device="cpu",
                                               max_epochs=1, batch_size=1)
    provider.train(tmp_path, tmp_path / "run", "cpu-instruct", settings, replay=REPLAY, confirm=True)
    hf_sft.run(tmp_path / "run/input", tmp_path / "model", tmp_path / "checkpoints")
    result, exported = verify_artifact(tmp_path / "model")
    assert exported == spec
    assert calls == [(spec.base_model, spec.tokenizer_revision)] * 2
    assert result["evaluation"] == {"status": "complete", "completed": 4, "total": 4}
