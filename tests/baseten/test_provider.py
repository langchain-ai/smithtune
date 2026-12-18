from __future__ import annotations

from tests.binding_fixtures import bound_row

from dataclasses import asdict, dataclass, replace
import hashlib
import io
import json
from pathlib import Path
from types import SimpleNamespace
import urllib.error
import urllib.parse

import pytest

from smithtune import dataset, get_version
from smithtune.providers.baseten import CAPACITY, provider as baseten
from smithtune.providers.base import CommonSFTSettings, ModelOptions, ModelSpec, PipelineError, TrainingOptions


class FakeModelInput:
    def __init__(self, values: list[int]) -> None:
        self._values = values

    @classmethod
    def from_ints(cls, values: list[int]) -> FakeModelInput:
        return cls(values)

    def to_ints(self) -> list[int]:
        return self._values


@dataclass
class FakeTensorData:
    data: list[float] | list[int]
    dtype: str
    shape: list[int]


@dataclass
class FakeDatum:
    model_input: FakeModelInput
    loss_fn_inputs: dict[str, FakeTensorData]
    source_id: int | None = None


FAKE_LOOPS_TYPES = SimpleNamespace(
    Datum=FakeDatum,
    ModelInput=FakeModelInput,
    TensorData=FakeTensorData,
)


class FakeManagement:
    def __init__(self, *, session_runs=None, inactive=None) -> None:
        self.session_runs = session_runs or []
        self.inactive = iter(inactive or [])
        self.session_lookups: list[str] = []
        self.deactivated: list[str] = []
        self.polled: list[str] = []

    def session_run_ids(self, session_id: str) -> list[str]:
        self.session_lookups.append(session_id)
        return self.session_runs

    def deactivate_run(self, run_id: str) -> None:
        self.deactivated.append(run_id)

    def run_is_inactive(self, run_id: str) -> bool:
        self.polled.append(run_id)
        return next(self.inactive)


class FakeFuture:
    def __init__(self, value) -> None:
        self.value = value

    def result(self):
        return self.value


class FakeAdamParams:
    def __init__(self, **values) -> None:
        self.values = values


class FakeTrainer:
    run_id = "baseten-run-1"

    def __init__(self, validation_losses=(1.0, 0.8, 0.9, 1.0, 1.1)) -> None:
        self.validation_losses = iter(validation_losses)
        self.forward_backward_sizes: list[int] = []
        self.forward_sizes: list[int] = []
        self.optimizer_params: list[FakeAdamParams] = []
        self.save_state_names: list[str] = []
        self.save_sampler_names: list[str] = []
        self.loaded: list[str] = []
        self.closed = False

    def forward_backward(self, batch):
        self.forward_backward_sizes.append(len(batch))
        return FakeFuture(SimpleNamespace(loss=0.5, metrics={"active_tokens": len(batch)}))

    def optim_step(self, params):
        self.optimizer_params.append(params)
        return FakeFuture(SimpleNamespace(metrics={"grad_norm": 1.0}))

    def forward(self, batch, loss):
        assert loss == "cross_entropy"
        self.forward_sizes.append(len(batch))
        return FakeFuture(
            SimpleNamespace(
                loss=next(self.validation_losses),
                metrics={"active_tokens": len(batch)},
            )
        )

    def save_state(self, name):
        self.save_state_names.append(name)
        return FakeFuture(SimpleNamespace(path=f"state://{name}"))

    def save_weights_for_sampler(self, name):
        self.save_sampler_names.append(name)
        return FakeFuture(SimpleNamespace(path=f"sampler://{name}"))

    def load_state_with_optimizer(self, path):
        self.loaded.append(path)
        return FakeFuture(SimpleNamespace(path=path))

    def close(self):
        self.closed = True


class FakeService:
    session_id = "session-1"

    def __init__(self, trainer: FakeTrainer) -> None:
        self.trainer = trainer
        self.service_client_calls: list[dict] = []
        self.create_calls: list[dict] = []

    def create_lora_training_client(self, **kwargs):
        self.create_calls.append(kwargs)
        return self.trainer


FAKE_LIFECYCLE_TYPES = SimpleNamespace(
    Datum=FakeDatum,
    ModelInput=FakeModelInput,
    TensorData=FakeTensorData,
    AdamParams=FakeAdamParams,
)


def test_plan_validates_the_approved_prepared_dataset_without_provider_calls(
    tmp_path: Path,
):
    _write_prepared_dataset(tmp_path)
    provider = baseten.BasetenProvider()

    plan = provider.plan(tmp_path, "approved-run", baseten.BasetenSFTSettings())

    assert plan["run_id"] == "approved-run"
    assert plan["provider"] == "baseten"
    assert plan["base_model"] == "Qwen/Qwen3.8-27B"
    assert plan["model"] == asdict(replace(baseten.DEFAULT_MODEL, trainer_max_seq_len=131_072))
    assert plan["dataset"] == {
        "source_rows": 100,
        "train_rows": 90,
        "validation_rows": 10,
        "test_rows": 0,
    }
    assert plan["config"] == {
        "tokenizer_model": "Qwen/Qwen3.8-27B",
        "tokenizer_revision": "1d4bf0f2ff6012fd82039f2fa52739d0dd7c60c0",
        "renderer": "hf_assistant",
        "thinking_trace_history_mode": "preserved",
        "max_seq_len": 131_072,
        "prepared_max_seq_len": 135_590,
        "lora_rank": 8,
        "learning_rate": 1e-4,
        "microbatch_token_budget": 262_144,
        "max_dropped_training_rows": 1,
        "sampler_checkpoints": "best",
        "effective_batch_size": 32,
        "max_epochs": 5,
        "validation_every_steps": None,
        "early_stopping_patience": None,
        "early_stopping_min_delta": 0.0,
        "seed": 42,
        "replicas": 1,
        "capacity": CAPACITY,
        "with_sampler": False,
    }


def test_baseten_provider_owns_its_model_profile():
    model = baseten.BasetenProvider().model_from_options(ModelOptions())

    assert model == baseten.MODEL_SPECS["qwen3p8-27b"]
    assert model.base_model == "Qwen/Qwen3.8-27B"
    assert model.provider == "baseten"
    assert model.max_seq_len == 262_144
    assert model.training_context_limit == 262_144


@pytest.mark.parametrize("context_tokens", [180_000, 262_144])
def test_qwen_training_passes_larger_context_to_loops(tmp_path, context_tokens):
    _write_prepared_dataset(tmp_path, model=baseten.DEFAULT_MODEL, max_context_tokens=context_tokens)
    trainer = FakeTrainer(validation_losses=[1.0])
    service = FakeService(trainer)

    def render(row, model, **kwargs):
        return [_datum(context_tokens if row["_source"]["example_id"] == "example-0" else 1)]

    provider = _provider(service, FakeManagement(inactive=[True]), render_fn=render)
    result = _train(provider, tmp_path, baseten.BasetenSFTSettings(max_epochs=1))

    plan = json.loads((tmp_path / "run/plan.json").read_text())
    assert result["status"] == "completed"
    assert plan["config"]["max_seq_len"] == context_tokens
    assert service.create_calls[0]["max_seq_len"] == context_tokens
    assert plan["dataset"]["train_rows"] == 90
    assert plan["dataset"].get("dropped_train_rows", []) == []


def test_model_resolution_rejects_unsupported_models():
    with pytest.raises(PipelineError, match="no supported baseten rendering configuration"):
        baseten.BasetenProvider().model_from_options(ModelOptions(model="unknown"))


def test_settings_resolution_uses_baseten_defaults_and_retains_supported_options():
    provider = baseten.BasetenProvider()

    assert provider.settings_from_options(TrainingOptions()) == baseten.BasetenSFTSettings()
    options = TrainingOptions(
        max_epochs=2,
        learning_rate=2e-4,
        early_stopping_min_delta=0.1,
        lora_rank=8,
        microbatch_token_budget=131_072,
        max_spend_usd=75.0,
        hourly_rate_usd=30.0,
        seed=7,
        replicas=2,
        spend_reserve_fraction=0.2,
        max_dropped_training_rows=0,
        validation_every_steps=4,
    )
    assert provider.settings_from_options(options) == baseten.BasetenSFTSettings(
        max_epochs=2,
        learning_rate=2e-4,
        early_stopping_min_delta=0.1,
        lora_rank=8,
        microbatch_token_budget=131_072,
        max_spend_usd=75.0,
        hourly_rate_usd=30.0,
        seed=7,
        replicas=2,
        spend_reserve_fraction=0.2,
        max_dropped_training_rows=0,
        validation_every_steps=4,
    )


@pytest.mark.parametrize("field", ["lora_alpha", "pipeline_depth"])
@pytest.mark.parametrize("value", [0, 4])
def test_settings_resolution_rejects_fireworks_options(field: str, value: int):
    options = replace(TrainingOptions(), **{field: value})

    with pytest.raises(PipelineError, match="Fireworks-only"):
        baseten.BasetenProvider().settings_from_options(options)


@pytest.mark.parametrize(
    ("field", "value"),
    [("lora_rank", 0), ("batch_size", 0), ("microbatch_token_budget", 0)],
)
def test_settings_resolution_validates_baseten_options(field: str, value: int):
    options = replace(TrainingOptions(), **{field: value})

    with pytest.raises(PipelineError):
        baseten.BasetenProvider().settings_from_options(options)


@pytest.mark.parametrize(
    ("validation_fraction", "test_fraction", "expected_validation", "expected_test"),
    [(None, None, 0.1, 0.1), (0.0, 0.2, 0.0, 0.2), (0.2, 0.0, 0.2, 0.0)],
)
def test_preparation_delegates_with_baseten_policy(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    validation_fraction: float | None,
    test_fraction: float | None,
    expected_validation: float,
    expected_test: float,
):
    calls = []
    contract = object()
    manifest = {"prepared": True}

    def prepare_dataset(*args, **kwargs):
        calls.append((args, kwargs))
        return manifest

    monkeypatch.setattr(dataset, "prepare_dataset", prepare_dataset)
    monkeypatch.setattr(baseten, "resolve_rendering_model", lambda model: model)
    capability_calls = []

    def capability_resolver(model, length):
        capability_calls.append((model, length))
        return baseten.BasetenModelCapability(model, 262_144)

    result = baseten.BasetenProvider(capability_resolver=capability_resolver).prepare(
        "workspace-id",
        "dataset-id",
        tmp_path,
        model_options=ModelOptions(),
        inference_contract=contract,
        validation_fraction=validation_fraction,
        test_fraction=test_fraction,
        fetch=False,
        check_render=False,
    )

    assert result is manifest
    assert capability_calls == [("Qwen/Qwen3.8-27B", 262_144)]
    assert calls == [
        (
            (
                "workspace-id",
                "dataset-id",
                baseten.MODEL_SPECS["qwen3p8-27b"],
                tmp_path,
            ),
            {
                "inference_contract": contract,
                "source_workspace_id": None,
                "split_from": None,
                "reasoning_policy": "omit",
                "validation_fraction": expected_validation,
                "test_fraction": expected_test,
                "fetch": False,
                "check_render": False,
                "sync_splits": True,
            },
        )
    ]


def test_preparation_rejects_invalid_model_before_fetching_data(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    def unexpected_prepare(*args, **kwargs):
        raise AssertionError("unsupported models must be rejected before data access")

    monkeypatch.setattr(dataset, "prepare_dataset", unexpected_prepare)

    with pytest.raises(PipelineError, match="no supported baseten rendering configuration"):
        baseten.BasetenProvider().prepare(
            "workspace-id",
            "dataset-id",
            tmp_path,
            model_options=ModelOptions(model="unknown"),
        )


@pytest.mark.parametrize(
    "settings",
    [
        CommonSFTSettings(),
        SimpleNamespace(**vars(baseten.BasetenSFTSettings()), validate=lambda: None),
    ],
)
def test_planning_requires_real_baseten_settings(tmp_path: Path, settings):
    _write_prepared_dataset(tmp_path)

    with pytest.raises(PipelineError, match="requires Baseten SFT settings"):
        baseten.BasetenProvider().plan(tmp_path, "approved-run", settings)


def test_capability_preflight_accepts_the_pinned_model_and_context():
    response = {
        "supported_models": [
            {
                "model_name": "Qwen/Qwen3.8-27B",
                "max_context_length": 262_144,
                "supports_vision_language": False,
            }
        ]
    }

    requests = []
    capability = baseten.fetch_model_capability(
        "Qwen/Qwen3.8-27B",
        131_072,
        api_key="fake-key",
        opener=lambda request, timeout: requests.append(request) or io.BytesIO(json.dumps(response).encode()),
    )

    assert capability.model_name == "Qwen/Qwen3.8-27B"
    assert capability.max_context_length == 262_144
    assert requests[0].get_header("User-agent") == f"smithtune/{get_version()}"


def test_capability_preflight_refuses_a_missing_model():
    response = {"supported_models": []}

    with pytest.raises(baseten.BasetenRuntimeError, match="does not advertise"):
        baseten.fetch_model_capability(
            "Qwen/Qwen3.8-27B",
            131_072,
            api_key="fake-key",
            opener=lambda request, timeout: io.BytesIO(json.dumps(response).encode()),
        )


def _capability_response(**overrides):
    entry = {
        "model_name": "Qwen/Qwen3.8-27B",
        "max_seq_len": 262_144,
        "max_enabled_seq_len": 262_144,
        "max_context_length": 262_144,
        "supports_vision_language": False,
        "enabled": True,
        "enablement_details": None,
    }
    entry.update(overrides)
    return {"supported_models": [entry]}


def _fetch_capability(response, required=131_072):
    return baseten.fetch_model_capability(
        "Qwen/Qwen3.8-27B",
        required,
        api_key="fake-key",
        opener=lambda request, timeout: io.BytesIO(json.dumps(response).encode()),
    )


def test_capability_preflight_keeps_the_enablement_fields_for_an_enabled_model():
    capability = _fetch_capability(_capability_response(max_enabled_seq_len=131_072))

    assert capability.enabled is True
    assert capability.max_seq_len == 262_144
    assert capability.max_enabled_seq_len == 131_072
    assert capability.enablement_details is None
    assert asdict(capability)["max_enabled_seq_len"] == 131_072


def test_capability_preflight_refuses_a_model_the_workspace_cannot_run():
    response = _capability_response(
        max_seq_len=32_768,
        max_enabled_seq_len=0,
        max_context_length=32_768,
        enabled=False,
        enablement_details={
            "reason": "needs_approval",
            "reason_detail": (
                "This model is supported, but it requires hardware your "
                "workspace is not currently approved for."
            ),
            "remediation": (
                "Contact Baseten to have the required hardware approved for "
                "your workspace."
            ),
        },
    )

    with pytest.raises(baseten.BasetenModelNotEnabled) as failure:
        _fetch_capability(response, required=32_768)

    message = str(failure.value)
    assert "requires hardware your workspace is not currently approved for" in message
    assert "Contact Baseten to have the required hardware approved" in message
    assert failure.value.reason == "needs_approval"
    assert failure.value.model == "Qwen/Qwen3.8-27B"
    assert isinstance(failure.value, baseten.BasetenRuntimeError)


def test_disabled_model_is_refused_even_with_a_sufficient_context_limit():
    # The deprecated catalog ceiling alone would have cleared preflight.
    response = _capability_response(enabled=False, enablement_details=None)

    with pytest.raises(baseten.BasetenModelNotEnabled, match="not enabled for the model"):
        _fetch_capability(response)


@pytest.mark.parametrize("reason", ["loops_not_enabled", "a_reason_this_client_predates"])
def test_unrecognized_enablement_reasons_are_reported_verbatim(reason: str):
    response = _capability_response(
        enabled=False, enablement_details={"reason": reason},
    )

    with pytest.raises(baseten.BasetenModelNotEnabled) as failure:
        _fetch_capability(response)

    assert failure.value.reason == reason
    assert reason in str(failure.value)


def test_enabled_sequence_length_below_the_request_is_refused():
    response = _capability_response(max_enabled_seq_len=65_536)

    with pytest.raises(
        baseten.BasetenRuntimeError,
        match="enabled for 65,536 tokens.*pass --max-seq-len 65536 to prepare",
    ):
        _fetch_capability(response, required=131_072)


def test_enabled_sequence_length_at_the_request_is_accepted():
    capability = _fetch_capability(
        _capability_response(max_enabled_seq_len=131_072), required=131_072
    )

    assert capability.max_enabled_seq_len == 131_072


def test_capability_preflight_accepts_a_response_without_the_enablement_fields():
    response = {
        "supported_models": [
            {
                "model_name": "Qwen/Qwen3.8-27B",
                "max_context_length": 262_144,
                "supports_vision_language": False,
            }
        ]
    }

    capability = _fetch_capability(response)

    assert capability.max_context_length == 262_144
    assert capability.enabled is None
    assert capability.max_seq_len is None
    assert capability.max_enabled_seq_len is None
    assert capability.enablement_details is None


@pytest.mark.parametrize(
    ("overrides", "message"),
    [
        ({"enabled": "true"}, "invalid model enablement flag"),
        ({"enabled": 1}, "invalid model enablement flag"),
        ({"enabled": None}, "invalid model enablement flag"),
        ({"max_enabled_seq_len": None}, "invalid max_enabled_seq_len"),
        ({"max_enabled_seq_len": -1}, "invalid max_enabled_seq_len"),
        ({"max_enabled_seq_len": True}, "invalid max_enabled_seq_len"),
        ({"max_enabled_seq_len": "65536"}, "invalid max_enabled_seq_len"),
        ({"max_seq_len": None}, "invalid max_seq_len"),
        ({"max_seq_len": 1.5}, "invalid max_seq_len"),
        ({"enabled": False, "enablement_details": []}, "invalid model enablement details"),
        ({"enabled": False, "enablement_details": "needs_approval"}, "invalid model enablement details"),
        ({"enabled": False, "enablement_details": {"reason": 7}}, "invalid model enablement details"),
        ({"enabled": False, "enablement_details": {"remediation": " "}}, "invalid model enablement details"),
        ({"serverless": "true"}, "invalid serverless flag"),
        ({"serverless": 1}, "invalid serverless flag"),
    ],
)
def test_malformed_enablement_fields_are_rejected(overrides: dict, message: str):
    with pytest.raises(baseten.BasetenRuntimeError, match=message):
        _fetch_capability(_capability_response(**overrides))


@pytest.mark.parametrize(("overrides", "expected"), [
    ({"serverless": True}, True),
    ({"serverless": False}, False),
    # Baseten omits the flag for workspaces without serverless Loops.
    ({}, None),
])
def test_capability_preflight_asks_about_trainer_only_runs_and_keeps_the_serverless_flag(
    overrides: dict, expected: bool | None,
):
    requests = []

    def opener(request, timeout):
        requests.append(request)
        return io.BytesIO(json.dumps(_capability_response(**overrides)).encode())

    capability = baseten.fetch_model_capability(
        "Qwen/Qwen3.8-27B", 131_072, api_key="fake-key", opener=opener,
    )

    assert capability.serverless is expected
    assert len(requests) == 1
    assert urllib.parse.parse_qs(urllib.parse.urlsplit(requests[0].full_url).query) == {"use_case": ["sft"]}


def test_capability_read_retries_a_transient_response_with_bounded_backoff():
    response = {
        "supported_models": [
            {"model_name": "Qwen/Qwen3.8-27B", "max_context_length": 131_072}
        ]
    }
    calls = 0
    sleeps: list[float] = []

    def opener(request, timeout):
        nonlocal calls
        calls += 1
        if calls == 1:
            raise urllib.error.HTTPError("fake", 429, "busy", {}, None)
        return io.BytesIO(json.dumps(response).encode())

    capability = baseten.fetch_model_capability(
        "Qwen/Qwen3.8-27B",
        131_072,
        api_key="fake-key",
        opener=opener,
        sleeper=sleeps.append,
    )

    assert capability.max_context_length == 131_072
    assert calls == 2
    assert sleeps == [1.0]


@pytest.mark.parametrize(
    ("field", "value", "config_field"),
    [
        ("max_epochs", 6, "max_epochs"),
        ("lora_rank", 16, "lora_rank"),
        ("batch_size", 16, "effective_batch_size"),
        ("early_stopping_patience", 2, "early_stopping_patience"),
        ("seed", 7, "seed"),
        ("replicas", 2, "replicas"),
        ("max_dropped_training_rows", 0, "max_dropped_training_rows"),
        ("validation_every_steps", 4, "validation_every_steps"),
    ],
)
def test_baseten_training_policy_is_configurable(
    tmp_path: Path, field: str, value: int, config_field: str
):
    _write_prepared_dataset(tmp_path)
    settings = baseten.BasetenSFTSettings(**{field: value})

    plan = baseten.BasetenProvider().plan(tmp_path, "approved-run", settings)

    assert plan["config"][config_field] == value


@pytest.mark.parametrize(
    ("field", "value", "message"),
    [
        ("max_epochs", 0, None),
        ("early_stopping_patience", 0, None),
        ("lora_rank", 0, None),
        ("lora_rank", 1.5, None),
        ("batch_size", True, None),
        ("seed", -1, None),
        ("seed", 1.5, None),
        ("replicas", 0, None),
        ("replicas", 1.5, None),
        ("max_dropped_training_rows", -1, None),
        ("max_dropped_training_rows", 1.5, None),
        ("spend_reserve_fraction", -0.1, None),
        ("spend_reserve_fraction", 1.0, None),
        ("spend_reserve_fraction", float("nan"), None),
        ("learning_rate", float("nan"), "finite"),
        ("early_stopping_min_delta", float("inf"), "finite"),
        ("max_epochs", float("nan"), "finite"),
        ("microbatch_token_budget", float("inf"), "finite"),
    ],
)
def test_invalid_settings_are_rejected_before_provisioning(
    tmp_path: Path, field: str, value, message: str | None
):
    _write_prepared_dataset(tmp_path)
    service = FakeService(FakeTrainer())
    provider = _provider(service, FakeManagement())

    with pytest.raises(PipelineError, match=message):
        _train(provider, tmp_path, baseten.BasetenSFTSettings(**{field: value}))

    assert service.service_client_calls == []
    assert service.create_calls == []


@pytest.mark.parametrize(
    "invalid_count", ["train-mismatch", "test-mismatch", "source-undercount", "empty-train", "empty-validation"]
)
def test_prepared_dataset_counts_are_validated_before_provisioning(
    tmp_path: Path, invalid_count: str
):
    _write_prepared_dataset(tmp_path)
    prepared = tmp_path / "prepared"
    manifest_path = prepared / "manifest.json"
    manifest = json.loads(manifest_path.read_text())
    if invalid_count == "source-undercount":
        manifest["langsmith"]["examples"] = 99
    elif invalid_count.startswith("empty-"):
        split = invalid_count.removeprefix("empty-")
        (prepared / f"{split}.jsonl").write_text("")
        manifest["split"][split] = 0
    else:
        split = invalid_count.removesuffix("-mismatch")
        manifest["split"][split] += 1
    manifest_path.write_text(json.dumps(manifest))
    service = FakeService(FakeTrainer())
    provider = _provider(service, FakeManagement())

    with pytest.raises(PipelineError):
        _train(provider, tmp_path, run_id="invalid-dataset-run")

    assert service.service_client_calls == []
    assert service.create_calls == []


def test_capability_failure_happens_before_paid_provisioning(tmp_path: Path):
    _write_prepared_dataset(tmp_path)
    provider = _provider(
        FakeService(FakeTrainer()),
        FakeManagement(inactive=[]),
        capability_resolver=lambda model, length: (_ for _ in ()).throw(
            baseten.BasetenRuntimeError("context limit is too low")
        ),
        service_factory=lambda: (_ for _ in ()).throw(
            AssertionError("paid provisioning must not start")
        ),
    )

    with pytest.raises(baseten.BasetenRuntimeError, match="context limit"):
        _train(provider, tmp_path)


@pytest.mark.parametrize(
    "override_name",
    ["LOOPS_REUSE_FROM_RUN_ID", "LOOPS_REUSE_FROM_SESSION_ID"],
)
def test_loops_reuse_overrides_are_rejected_before_capability_or_provisioning(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, override_name: str
):
    _write_prepared_dataset(tmp_path)
    monkeypatch.setenv(override_name, "value-must-not-be-reported")
    service = FakeService(FakeTrainer())
    capability_calls: list[str] = []
    provider = _provider(
        service,
        FakeManagement(inactive=[]),
        capability_resolver=lambda model, length: capability_calls.append(model),
    )

    with pytest.raises(PipelineError, match=override_name) as captured:
        _train(provider, tmp_path)

    assert "value-must-not-be-reported" not in str(captured.value)
    assert capability_calls == []
    assert service.service_client_calls == []
    assert service.create_calls == []


def test_budget_omission_never_reads_the_clock():
    guard = baseten.BudgetGuard(
        None,
        None,
        clock=lambda: (_ for _ in ()).throw(AssertionError("clock must stay unused")),
    )

    guard.start()
    guard.check("training")

    assert guard.maximum_active_seconds is None
    assert guard.elapsed_seconds == 0.0


def test_budget_uses_the_ninety_percent_active_time_limit():
    times = iter([100.0, 8_199.9, 8_200.1])
    guard = baseten.BudgetGuard(75.0, 30.0, clock=lambda: next(times))

    guard.start()
    guard.check("optimizer step")
    with pytest.raises(baseten.BudgetExceeded, match="optimizer step"):
        guard.check("optimizer step")

    assert guard.maximum_active_seconds == 8_100.0


@pytest.mark.parametrize(
    ("max_spend_usd", "hourly_rate_usd", "reserve", "expected"),
    [
        (None, None, 0.1, None),
        (75.0, 30.0, 0.1, 8_100.0),
        (75.0, 30.0, 0.2, 7_200.0),
        (75.0, 30.0, 0.0, 9_000.0),
    ],
)
def test_settings_plan_and_runtime_guard_agree_on_budget_duration(
    tmp_path: Path, max_spend_usd, hourly_rate_usd, reserve, expected
):
    _write_prepared_dataset(tmp_path)
    settings = baseten.BasetenSFTSettings(
        max_spend_usd=max_spend_usd, hourly_rate_usd=hourly_rate_usd,
        spend_reserve_fraction=reserve,
    )

    plan = baseten.BasetenProvider().plan(tmp_path, "approved-run", settings)
    guard = baseten.BudgetGuard(
        max_spend_usd, hourly_rate_usd, spend_reserve_fraction=reserve
    )

    assert settings.maximum_active_seconds() == expected
    assert plan["budget"]["maximum_active_seconds"] == expected
    assert plan["budget"]["spend_reserve_fraction"] == reserve
    assert guard.maximum_active_seconds == expected


@pytest.mark.parametrize(
    ("max_spend_usd", "hourly_rate_usd"),
    [
        (75.0, None),
        (None, 30.0),
        (0.0, 30.0),
        (75.0, -1.0),
        (float("inf"), 30.0),
        (75.0, float("nan")),
        (True, 30.0),
        (75.0, "30"),
    ],
)
def test_settings_and_runtime_guard_reject_the_same_invalid_budget(
    max_spend_usd, hourly_rate_usd
):
    settings = baseten.BasetenSFTSettings(
        max_spend_usd=max_spend_usd, hourly_rate_usd=hourly_rate_usd
    )

    with pytest.raises(PipelineError) as settings_error:
        settings.validate()
    with pytest.raises(PipelineError) as guard_error:
        baseten.BudgetGuard(max_spend_usd, hourly_rate_usd)

    assert str(settings_error.value) == str(guard_error.value)


def test_cleanup_deactivates_the_exact_run_and_polls_until_inactive():
    management = FakeManagement(inactive=[False, True])
    sleeps: list[float] = []

    targets = baseten.deactivate_identity(
        run_id="baseten-run-1",
        session_id="session-1",
        management=management,
        sleeper=sleeps.append,
    )

    assert targets == ["baseten-run-1"]
    assert management.session_lookups == []
    assert management.deactivated == ["baseten-run-1"]
    assert management.polled == ["baseten-run-1", "baseten-run-1"]
    assert sleeps == [1.0]


def test_cleanup_falls_back_to_every_run_in_the_recorded_session():
    management = FakeManagement(session_runs=["run-2", "run-1"], inactive=[True, True])

    targets = baseten.deactivate_identity(
        run_id=None,
        session_id="session-1",
        management=management,
        sleeper=lambda seconds: None,
    )

    assert targets == ["run-1", "run-2"]
    assert management.deactivated == ["run-1", "run-2"]


def test_idempotent_remote_calls_retry_only_transient_statuses():
    attempts = 0
    sleeps: list[float] = []

    def operation():
        nonlocal attempts
        attempts += 1
        if attempts < 3:
            raise urllib.error.HTTPError("fake", 503, "unavailable", {}, None)
        return "ready"

    assert baseten.retry_idempotent(operation, sleeper=sleeps.append) == "ready"
    assert attempts == 3
    assert sleeps == [1.0, 2.0]

    with pytest.raises(urllib.error.HTTPError):
        baseten.retry_idempotent(
            lambda: (_ for _ in ()).throw(
                urllib.error.HTTPError("fake", 401, "unauthorized", {}, None)
            ),
            sleeper=lambda seconds: (_ for _ in ()).throw(
                AssertionError("authentication failures must not retry")
            ),
        )


@pytest.mark.parametrize("failure_kind", ["connect", "http-503", "server-shutdown"])
def test_idempotent_remote_calls_retry_installed_transient_exception_types(
    failure_kind: str,
):
    import httpx2 as httpx
    from baseten.loops import ServerShutdownError

    request = httpx.Request("GET", "https://example.invalid/status")

    def failure():
        if failure_kind == "connect":
            return httpx.ConnectError("disconnected", request=request)
        if failure_kind == "http-503":
            response = httpx.Response(503, request=request)
            return httpx.HTTPStatusError(
                "service unavailable", request=request, response=response
            )
        return ServerShutdownError("server is shutting down")

    calls = 0
    sleeps: list[float] = []

    def operation():
        nonlocal calls
        calls += 1
        if calls == 1:
            raise failure()
        return "ready"

    assert baseten.retry_idempotent(operation, sleeper=sleeps.append) == "ready"
    assert calls == 2
    assert sleeps == [1.0]


def test_train_runs_forward_only_validation_selects_the_best_checkpoint_and_cleans_up(
    tmp_path: Path,
):
    _write_prepared_dataset(tmp_path)
    trainer = FakeTrainer()
    service = FakeService(trainer)
    management = FakeManagement(inactive=[True])
    provider = _provider(
        service,
        management,
        monotonic=lambda: (_ for _ in ()).throw(
            AssertionError("unbudgeted training must not read the clock")
        ),
    )
    run_dir = tmp_path / "run"

    result = _train(provider, tmp_path)

    assert result["status"] == "completed"
    assert result["best_epoch"] == 2
    assert result["best_step"] == 6
    assert result["best_resumable_state_uri"] == "state://approved-run-state-epoch-2"
    assert result["best_sampler_weights_uri"] == "sampler://approved-run-sampler-epoch-2"
    assert result["last_resumable_state_uri"] == "state://approved-run-state-epoch-5"
    assert result["stopped_early"] is False
    assert trainer.forward_backward_sizes == [32, 32, 26] * 5
    assert trainer.forward_sizes == [10] * 5
    assert len(trainer.optimizer_params) == 15
    assert trainer.save_state_names == [
        "approved-run-state-epoch-1",
        "approved-run-state-epoch-2",
        "approved-run-state-epoch-3",
        "approved-run-state-epoch-4",
        "approved-run-state-epoch-5",
    ]
    assert trainer.save_sampler_names == [
        "approved-run-sampler-epoch-1",
        "approved-run-sampler-epoch-2",
    ]
    assert trainer.closed is True
    assert management.deactivated == ["baseten-run-1"]
    assert service.service_client_calls == [
        {"availability_model": "dedicated", "client_info": f"smithtune/{get_version()}"}
    ]
    assert service.create_calls == [
        {
            "base_model": "Qwen/Qwen3.8-27B",
            "rank": 8,
            "replicas": 1,
            "seed": 42,
            "max_seq_len": 131_072,
            "with_sampler": False,
            "name": "approved-run",
        }
    ]
    assert json.loads((run_dir / "run-state.json").read_text())["status"] == "completed"
    assert len(json.loads((run_dir / "epochs.json").read_text())) == 5
    validations = json.loads((run_dir / "validations.json").read_text())
    assert [item["step"] for item in validations] == [3, 6, 9, 12, 15]
    assert all(item["epoch_end"] for item in validations)
    assert json.loads((run_dir / "result.json").read_text()) == result



@pytest.mark.parametrize(("serverless", "note"), [
    (True, "for LoRA rank 8 at 131,072 tokens, and may use serverless capacity"),
    (False, "does not offer serverless Loops for Qwen/Qwen3.8-27B"),
    (None, "does not offer serverless Loops for Qwen/Qwen3.8-27B"),
])
def test_train_explains_placement_and_leaves_the_scope_to_baseten(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], serverless: bool | None, note: str,
):
    _write_prepared_dataset(tmp_path)
    service = FakeService(FakeTrainer())
    provider = _provider(
        service, FakeManagement(inactive=[True]),
        capability_resolver=lambda model, length: baseten.BasetenModelCapability(
            model, length, serverless=serverless,
        ),
    )

    result = _train(provider, tmp_path)

    assert note in capsys.readouterr().err
    assert result["capability"]["serverless"] is serverless
    assert result["configuration"]["capacity"] == CAPACITY
    assert "scope" not in service.create_calls[0]


def test_plan_estimates_steps_from_all_assistant_targets_without_rendering(tmp_path: Path):
    _write_prepared_dataset(tmp_path)
    rows_path = tmp_path / "prepared/train.jsonl"
    rows = [json.loads(line) for line in rows_path.read_text().splitlines()]
    for row in rows:
        row["messages"].extend([
            {"role": "assistant", "content": "", "tool_calls": [{"id": "call"}]},
            {"role": "assistant", "reasoning_content": "Consider the answer"},
            {"role": "assistant", "content": ""},
        ])
    rows_path.write_text("".join(json.dumps(row) + "\n" for row in rows))

    def unexpected_call(*args, **kwargs):
        raise AssertionError("free plan must not render or contact Baseten")

    provider = baseten.BasetenProvider(
        renderer_factory=unexpected_call, render_fn=unexpected_call,
        service_factory=unexpected_call, capability_resolver=unexpected_call,
    )
    plan = provider.plan(tmp_path, "approved-run", baseten.BasetenSFTSettings(
        max_epochs=2, validation_every_steps=4,
    ))

    assert plan["training_schedule"] == {
        "training_units": 270,
        "training_unit": "assistant_targets",
        "estimate": True,
        "steps_per_epoch": 9,
        "max_optimizer_steps": 18,
        "expected_validation_passes": 6,
        "step_unit": "optimizer_updates",
        "early_stopping_patience_unit": "epochs",
    }


def test_runtime_schedule_counts_retained_rendered_datums_before_provisioning(tmp_path: Path):
    _write_prepared_dataset(tmp_path)
    trainer = FakeTrainer(validation_losses=[1.0])
    service = FakeService(trainer)

    def render(row, model, **kwargs):
        index = int(row["_source"]["example_id"].split("-")[-1])
        if index == 0:
            return [_datum(1), _datum(131_073)]
        if index < 90:
            return [_datum(1) for _ in range(3)]
        return [_datum(1)]

    original_create = service.create_lora_training_client

    def create(**kwargs):
        schedule = json.loads((tmp_path / "run/plan.json").read_text())["training_schedule"]
        assert schedule == {
            "training_units": 267,
            "training_unit": "rendered_datums",
            "estimate": False,
            "steps_per_epoch": 9,
            "max_optimizer_steps": 9,
            "expected_validation_passes": 1,
            "step_unit": "optimizer_updates",
            "early_stopping_patience_unit": "epochs",
        }
        return original_create(**kwargs)

    service.create_lora_training_client = create
    result = _train(_provider(service, FakeManagement(inactive=[True]), render_fn=render),
                    tmp_path, baseten.BasetenSFTSettings(max_epochs=1))

    assert result["completed_step"] == 9
    assert result["split"]["train_rows"] == 89


def test_step_validation_uses_global_intervals_and_deduplicates_epoch_boundaries(tmp_path: Path):
    _write_prepared_dataset(tmp_path)
    trainer = FakeTrainer(validation_losses=[1.0, 0.9, 0.8, 0.7, 0.6, 0.5])
    provider = _provider(FakeService(trainer), FakeManagement(inactive=[True]))

    result = _train(provider, tmp_path, baseten.BasetenSFTSettings(
        max_epochs=3, validation_every_steps=2,
    ))

    assert [(item["epoch"], item["step"]) for item in result["validations"]] == [
        (1, 2), (1, 3), (2, 4), (2, 6), (3, 8), (3, 9),
    ]
    assert [item["step"] for item in result["epochs"]] == [3, 6, 9]
    assert len(trainer.forward_sizes) == 6
    assert trainer.save_state_names == [
        f"approved-run-state-step-{step}" for step in (2, 3, 4, 6, 8, 9)
    ]
    assert json.loads((tmp_path / "run/validations.json").read_text()) == result["validations"]


def test_step_validation_counts_optimizer_updates_after_accumulation(tmp_path: Path):
    _write_prepared_dataset(tmp_path)
    trainer = FakeTrainer(validation_losses=[1.0, 0.9, 0.8])
    boundaries = []
    original_forward = trainer.forward

    def forward(batch, loss):
        boundaries.append((len(trainer.optimizer_params), sum(trainer.forward_backward_sizes)))
        return original_forward(batch, loss)

    trainer.forward = forward
    result = _train(_provider(FakeService(trainer), FakeManagement(inactive=[True])),
                    tmp_path, baseten.BasetenSFTSettings(
                        max_epochs=1, validation_every_steps=1, microbatch_token_budget=10,
                    ))

    assert boundaries == [(1, 32), (2, 64), (3, 90)]
    assert [item["step"] for item in result["validations"]] == [1, 2, 3]
    assert len(trainer.forward_backward_sizes) > 3


@pytest.mark.parametrize("patience", [None, 1])
def test_mid_epoch_best_is_retained_and_only_opt_in_epoch_patience_stops_training(tmp_path: Path, patience):
    _write_prepared_dataset(tmp_path)
    trainer = FakeTrainer(validation_losses=[0.1, 0.8, 0.5, 0.7, 0.4, 0.9])
    result = _train(_provider(FakeService(trainer), FakeManagement(inactive=[True])),
                    tmp_path, baseten.BasetenSFTSettings(
                        max_epochs=3 if patience is None else 5,
                        validation_every_steps=2, early_stopping_patience=patience,
                    ))

    assert result["stopped_early"] is (patience is not None)
    assert [item["validation_loss"] for item in result["epochs"]] == [0.8, 0.7, 0.9]
    assert result["best_epoch"] == 1
    assert result["best_step"] == 2
    assert result["best_resumable_state_uri"] == "state://approved-run-state-step-2"
    assert result["best_sampler_weights_uri"] == "sampler://approved-run-sampler-step-2"
    assert result["last_resumable_state_uri"] == "state://approved-run-state-step-9"
    state = json.loads((tmp_path / "run/run-state.json").read_text())
    assert state["best_step"] == 2
    assert state["best_resumable_state_uri"] == result["best_resumable_state_uri"]
    assert state["best_sampler_weights_uri"] == result["best_sampler_weights_uri"]


@pytest.mark.parametrize("failure_at", ["validation", "state", "sampler", "budget", "interruption"])
def test_step_validation_preserves_prior_coherent_best_on_later_failure(tmp_path: Path, failure_at):
    _write_prepared_dataset(tmp_path)
    trainer = FakeTrainer(validation_losses=[0.5, 0.1])
    now = 0.0
    forward = trainer.forward
    save_state = trainer.save_state
    save_sampler = trainer.save_weights_for_sampler
    validated = 0

    def assert_prior_best():
        saved = json.loads((tmp_path / "run/validations.json").read_text())
        assert [item["step"] for item in saved] == [2]
        state = json.loads((tmp_path / "run/run-state.json").read_text())
        assert state["best_step"] == 2

    def fail_forward(batch, loss):
        nonlocal validated
        validated += 1
        if validated == 2:
            assert_prior_best()
            if failure_at == "validation":
                raise RuntimeError("validation failed")
            if failure_at == "interruption":
                raise baseten.TerminationRequested("interrupted")
        return forward(batch, loss)

    def fail_state(name):
        nonlocal now
        if name.endswith("step-3"):
            assert_prior_best()
            if failure_at == "state":
                raise RuntimeError("state failed")
            if failure_at == "budget":
                now = 8_100.0
        return save_state(name)

    def fail_sampler(name):
        if name.endswith("step-3") and failure_at == "sampler":
            assert_prior_best()
            raise RuntimeError("sampler failed")
        return save_sampler(name)

    trainer.forward = fail_forward
    trainer.save_state = fail_state
    trainer.save_weights_for_sampler = fail_sampler
    management = FakeManagement(inactive=[True])
    provider = _provider(FakeService(trainer), management, monotonic=lambda: now)
    settings = baseten.BasetenSFTSettings(
        max_epochs=2, validation_every_steps=2, max_spend_usd=75.0, hourly_rate_usd=30.0,
    )
    if failure_at == "budget":
        _train(provider, tmp_path, settings)
    else:
        exception = baseten.TerminationRequested if failure_at == "interruption" else RuntimeError
        with pytest.raises(exception):
            _train(provider, tmp_path, settings)

    result = json.loads((tmp_path / "run/result.json").read_text())
    assert result["status"] == ("budget_stopped" if failure_at == "budget" else "failed")
    assert result["best_epoch"] == 1
    assert result["best_step"] == 2
    assert result["best_resumable_state_uri"] == "state://approved-run-state-step-2"
    assert result["best_sampler_weights_uri"] == "sampler://approved-run-sampler-step-2"
    assert result["last_resumable_state_uri"] == result["best_resumable_state_uri"]
    assert [item["step"] for item in result["validations"]] == [2]
    assert len(trainer.forward_sizes) <= 2
    assert trainer.closed is True
    assert management.deactivated == ["baseten-run-1"]


def test_validation_retry_stops_if_budget_expires_during_backoff(tmp_path: Path):
    _write_prepared_dataset(tmp_path)
    trainer = FakeTrainer()
    now = 0.0
    attempts = 0

    def forward(batch, loss):
        nonlocal attempts
        attempts += 1
        raise urllib.error.HTTPError("fake", 503, "unavailable", {}, None)

    def backoff(seconds):
        nonlocal now
        now = 8_100.0

    trainer.forward = forward
    provider = _provider(FakeService(trainer), FakeManagement(inactive=[True]),
                         monotonic=lambda: now, sleeper=backoff)
    result = _train(provider, tmp_path, baseten.BasetenSFTSettings(
        validation_every_steps=1, max_spend_usd=75.0, hourly_rate_usd=30.0,
    ))

    assert result["status"] == "budget_stopped"
    assert attempts == 1
    assert len(trainer.optimizer_params) == 1
    assert result["validations"] == []
    assert result["best_step"] is None


def test_audit_hashes_distinguish_base_models_with_identical_rendering_and_settings(
    tmp_path: Path,
):
    _write_prepared_dataset(tmp_path)
    provider = baseten.BasetenProvider()
    settings = baseten.BasetenSFTSettings()
    manifest_path = tmp_path / "prepared/manifest.json"
    manifest = json.loads(manifest_path.read_text())
    original_plan = provider.plan(tmp_path, "audit-run", settings)
    original_audit = baseten._audit_identity(tmp_path, manifest, original_plan)

    manifest["model"]["base_model"] = "other/model-with-the-same-tokenizer"
    manifest_path.write_text(json.dumps(manifest))
    changed_plan = provider.plan(tmp_path, "audit-run", settings)
    changed_audit = baseten._audit_identity(tmp_path, manifest, changed_plan)

    assert changed_plan["model"] == {
        **original_plan["model"], "base_model": "other/model-with-the-same-tokenizer",
    }
    assert original_plan["config"] == changed_plan["config"]
    assert original_plan["budget"] == changed_plan["budget"]
    for key in ("source_dataset_identity", "split_files_sha256", "renderer_sha256"):
        assert original_audit[key] == changed_audit[key]
    assert original_audit["model_identity"] == original_plan["model"]
    assert changed_audit["model_identity"] == changed_plan["model"]
    assert original_audit["model_sha256"] != changed_audit["model_sha256"]
    assert original_audit["settings_sha256"] != changed_audit["settings_sha256"]


def test_strict_lowest_loss_checkpoint_is_separate_from_min_delta_patience(
    tmp_path: Path,
):
    _write_prepared_dataset(tmp_path)
    trainer = FakeTrainer(validation_losses=[1.0, 0.95])
    provider = _provider(
        FakeService(trainer), FakeManagement(inactive=[True])
    )
    settings = replace(
        baseten.BasetenSFTSettings(), early_stopping_min_delta=0.1, early_stopping_patience=1
    )

    result = _train(provider, tmp_path, settings)

    assert result["best_epoch"] == 2
    assert result["best_sampler_weights_uri"] == "sampler://approved-run-sampler-epoch-2"
    assert result["stopped_early"] is True
    assert len(result["epochs"]) == 2
    assert trainer.save_sampler_names == [
        "approved-run-sampler-epoch-1",
        "approved-run-sampler-epoch-2",
    ]


@pytest.mark.parametrize(
    ("oversized_indices", "maximum_drops"), [({7}, 1), ({7, 9}, 2)],
    ids=["default-one-row", "configured-two-rows"],
)
def test_trainer_sequence_policy_drops_complete_rows_within_configured_allowance(
    tmp_path: Path, oversized_indices: set[int], maximum_drops: int,
):
    _write_prepared_dataset(tmp_path)
    trainer = FakeTrainer(validation_losses=[1.0])
    service = FakeService(trainer)
    trained_datums: list[tuple[int, int]] = []
    original_forward_backward = trainer.forward_backward

    def forward_backward(batch):
        trained_datums.extend(
            (datum.source_id, len(datum.model_input.to_ints())) for datum in batch
        )
        return original_forward_backward(batch)

    trainer.forward_backward = forward_backward

    def render(row, model, **kwargs):
        index = int(row["_source"]["example_id"].split("-")[-1])
        if index in oversized_indices:
            return [_datum(1, index), _datum(131_073, index)]
        return [_datum(131_072 if index == 8 else 1, index)]

    provider = _provider(
        service, FakeManagement(inactive=[True]), render_fn=render
    )
    run_dir = tmp_path / "run"

    result = _train(
        provider,
        tmp_path,
        baseten.BasetenSFTSettings(max_epochs=1, max_dropped_training_rows=maximum_drops),
    )

    plan = json.loads((run_dir / "plan.json").read_text())
    assert result["status"] == "completed"
    assert plan["config"]["prepared_max_seq_len"] == 135_590
    assert plan["config"]["max_seq_len"] == 131_072
    assert plan["dataset"] == {
        "source_rows": 100,
        "prepared_train_rows": 90,
        "train_rows": 90 - len(oversized_indices),
        "validation_rows": 10,
        "test_rows": 0,
        "dropped_train_rows": [
            {
                "prepared_index": index,
                "model_input_tokens": 131_073,
                "reason": "exceeds trainer limit of 131,072 tokens",
            }
            for index in sorted(oversized_indices)
        ],
    }
    assert result["split"] == plan["dataset"]
    assert len(trained_datums) == 90 - len(oversized_indices)
    assert {index for index, _tokens in trained_datums} == set(range(90)) - oversized_indices
    assert (8, 131_072) in trained_datums
    assert trainer.forward_backward_sizes == [32, 32, 26 - len(oversized_indices)]
    assert trainer.forward_sizes == [10]
    assert service.create_calls[0]["max_seq_len"] == 131_072


@pytest.mark.parametrize(
    ("oversized_indices", "maximum_drops", "message"),
    [
        ({7, 8}, 1, "configured maximum dropped training rows is 1"),
        ({7}, 0, "configured maximum dropped training rows is 0"),
        ({90}, 1, "validation data exceeds"),
    ],
    ids=["multiple-training-rows", "no-drops-allowed", "validation-row"],
)
def test_trainer_sequence_policy_rejects_oversized_rows_before_provisioning(
    tmp_path: Path, oversized_indices: set[int], maximum_drops: int, message: str
):
    _write_prepared_dataset(tmp_path)
    trainer = FakeTrainer()
    service = FakeService(trainer)

    def render(row, model, **kwargs):
        index = int(row["_source"]["example_id"].split("-")[-1])
        return [_datum(131_073 if index in oversized_indices else 1, index)]

    provider = _provider(service, FakeManagement(), render_fn=render)

    with pytest.raises(baseten.BasetenDataError, match=message):
        _train(
            provider,
            tmp_path,
            baseten.BasetenSFTSettings(max_epochs=1, max_dropped_training_rows=maximum_drops),
        )

    assert service.service_client_calls == []
    assert service.create_calls == []
    assert trainer.forward_backward_sizes == []
    assert trainer.forward_sizes == []


def test_audit_identity_is_durable_before_service_creation(tmp_path: Path):
    _write_prepared_dataset(tmp_path)
    run_dir = tmp_path / "run"
    trainer = FakeTrainer(validation_losses=[1.0])
    service = FakeService(trainer)
    state_at_service_creation: dict = {}

    def service_factory(**kwargs):
        service.service_client_calls.append(kwargs)
        state_at_service_creation.update(
            json.loads((run_dir / "run-state.json").read_text())
        )
        return service

    provider = _provider(
        service,
        FakeManagement(inactive=[True]),
        service_factory=service_factory,
    )

    _train(provider, tmp_path, baseten.BasetenSFTSettings(max_epochs=1))

    assert state_at_service_creation["started_at_utc"]
    assert state_at_service_creation["source_dataset_identity"] == {
        "workspace_id": "workspace-id",
        "dataset_id": "dataset-id",
        "examples": 100,
        "source_examples_sha256": "a" * 64,
    }
    split_hashes = state_at_service_creation["split_files_sha256"]
    for split in ("train", "validation", "test"):
        expected = hashlib.sha256(
            (tmp_path / "prepared" / f"{split}.jsonl").read_bytes()
        ).hexdigest()
        assert split_hashes[split] == expected
    assert len(state_at_service_creation["renderer_sha256"]) == 64
    assert len(state_at_service_creation["settings_sha256"]) == 64


def test_sigterm_handler_cleans_up_and_restores_the_previous_handler(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    _write_prepared_dataset(tmp_path)
    trainer = FakeTrainer()
    management = FakeManagement(inactive=[True])
    previous_handler = object()
    signal_calls: list[tuple[int, object]] = []
    signal_boundary = SimpleNamespace(
        SIGTERM=15,
        getsignal=lambda signal_number: previous_handler,
        signal=lambda signal_number, handler: signal_calls.append(
            (signal_number, handler)
        ),
    )
    monkeypatch.setattr(baseten, "signal", signal_boundary, raising=False)

    def terminate(batch):
        signal_calls[0][1](signal_boundary.SIGTERM, None)

    trainer.forward_backward = terminate
    provider = _provider(FakeService(trainer), management)

    with pytest.raises(baseten.TerminationRequested):
        _train(provider, tmp_path)

    assert trainer.closed is True
    assert management.deactivated == ["baseten-run-1"]
    assert signal_calls[-1] == (signal_boundary.SIGTERM, previous_handler)


def test_train_initializes_optimizer_state_from_the_explicit_checkpoint(tmp_path: Path):
    _write_prepared_dataset(tmp_path)
    trainer = FakeTrainer(validation_losses=[1.0])
    service = FakeService(trainer)
    provider = _provider(service, FakeManagement(inactive=[True]))

    _train(
        provider,
        tmp_path,
        baseten.BasetenSFTSettings(max_epochs=1),
        init_from_checkpoint="state://approved-external-checkpoint",
    )

    assert trainer.loaded == ["state://approved-external-checkpoint"]
    assert trainer.forward_backward_sizes


@pytest.mark.parametrize(
    ("checks_before_stop", "completed_epochs"),
    [
        pytest.param(8, 0, id="between-state-and-sampler"),
        pytest.param(10, 1, id="after-coherent-checkpoints"),
        pytest.param(11, 1, id="before-next-epoch"),
    ],
)
def test_budget_stop_only_publishes_coherent_epoch_checkpoints(
    tmp_path: Path, checks_before_stop: int, completed_epochs: int
):
    _write_prepared_dataset(tmp_path)
    trainer = FakeTrainer(validation_losses=[1.0])
    management = FakeManagement(inactive=[True])
    clock = iter([0.0, *([1.0] * checks_before_stop), 8_100.0, 8_100.0])
    provider = _provider(
        FakeService(trainer), management, monotonic=lambda: next(clock)
    )
    settings = baseten.BasetenSFTSettings(max_spend_usd=75.0, hourly_rate_usd=30.0)

    result = _train(provider, tmp_path, settings)

    assert result["status"] == "budget_stopped"
    assert result["budget"] == {
        "enabled": True,
        "max_spend_usd": 75.0,
        "hourly_rate_usd": 30.0,
        "spend_reserve_fraction": 0.1,
        "maximum_active_seconds": 8_100.0,
        "elapsed_seconds": 8_100.0,
        "stopped": True,
    }
    state_uri = "state://approved-run-state-epoch-1" if completed_epochs else None
    sampler_uri = "sampler://approved-run-sampler-epoch-1" if completed_epochs else None
    assert trainer.save_state_names == ["approved-run-state-epoch-1"]
    assert trainer.save_sampler_names == (["approved-run-sampler-epoch-1"] if completed_epochs else [])
    assert len(result["epochs"]) == completed_epochs
    assert result["last_resumable_state_uri"] == state_uri
    assert result["best_sampler_weights_uri"] == sampler_uri
    assert result["best_epoch"] == (1 if completed_epochs else None)
    state = json.loads((tmp_path / "run" / "run-state.json").read_text())
    assert state["completed_epoch"] == completed_epochs
    assert state["last_resumable_state_uri"] == state_uri
    assert state["best_sampler_weights_uri"] == sampler_uri
    assert trainer.closed is True
    assert management.deactivated == ["baseten-run-1"]


@pytest.mark.parametrize(
    ("times", "expected_loads"),
    [
        ([0.0, 8_100.0, 8_100.0], []),
        (
            [0.0, 8_099.0, 8_100.0, 8_100.0],
            ["state://approved-external-checkpoint"],
        ),
    ],
)
def test_budget_checks_before_and_after_checkpoint_initialization(
    tmp_path: Path, times: list[float], expected_loads: list[str]
):
    _write_prepared_dataset(tmp_path)
    trainer = FakeTrainer()
    clock = iter(times)
    provider = _provider(
        FakeService(trainer),
        FakeManagement(inactive=[True]),
        monotonic=lambda: next(clock),
    )
    settings = replace(
        baseten.BasetenSFTSettings(), max_spend_usd=75.0, hourly_rate_usd=30.0
    )

    result = _train(
        provider,
        tmp_path,
        settings,
        init_from_checkpoint="state://approved-external-checkpoint",
    )

    assert result["status"] == "budget_stopped"
    assert trainer.loaded == expected_loads
    assert trainer.forward_backward_sizes == []


def test_enabled_budget_takes_a_non_raising_snapshot_after_cleanup(tmp_path: Path):
    _write_prepared_dataset(tmp_path)
    trainer = FakeTrainer(validation_losses=[1.0])
    management = FakeManagement(inactive=[True])
    values = iter([0.0, *([1.0] * 11), 9_000.0])

    def clock():
        value = next(values)
        if value == 9_000.0:
            assert trainer.closed is True
            assert management.deactivated == ["baseten-run-1"]
        return value

    provider = _provider(
        FakeService(trainer), management, monotonic=clock
    )
    settings = replace(
        baseten.BasetenSFTSettings(),
        max_epochs=1,
        max_spend_usd=75.0,
        hourly_rate_usd=30.0,
    )

    result = _train(provider, tmp_path, settings)

    assert result["status"] == "completed"
    assert result["budget"]["elapsed_seconds"] == 9_000.0
    assert result["budget"]["stopped"] is False


@pytest.mark.parametrize("failure", [RuntimeError("remote mutation failed"), KeyboardInterrupt()])
def test_training_failure_and_baseexception_both_clean_up(tmp_path: Path, failure):
    _write_prepared_dataset(tmp_path)
    trainer = FakeTrainer()
    calls = 0

    def explode(batch):
        nonlocal calls
        calls += 1
        raise failure

    trainer.forward_backward = explode
    management = FakeManagement(inactive=[True])
    provider = _provider(FakeService(trainer), management)
    run_dir = tmp_path / "run"

    with pytest.raises(type(failure)):
        _train(provider, tmp_path)

    assert calls == 1
    assert trainer.closed is True
    assert management.deactivated == ["baseten-run-1"]
    assert json.loads((run_dir / "result.json").read_text())["status"] == "failed"


def test_failure_state_records_a_credential_safe_primary_error_summary(tmp_path: Path):
    _write_prepared_dataset(tmp_path)
    trainer = FakeTrainer()
    trainer.forward_backward = lambda batch: (_ for _ in ()).throw(
        RuntimeError("credential-material-must-not-be-recorded")
    )
    provider = _provider(
        FakeService(trainer), FakeManagement(inactive=[True])
    )
    run_dir = tmp_path / "run"

    with pytest.raises(RuntimeError, match="credential-material"):
        _train(provider, tmp_path)

    state_text = (run_dir / "run-state.json").read_text()
    state = json.loads(state_text)
    assert "credential-material-must-not-be-recorded" not in state_text
    assert state["primary_error"] == {
        "type": "RuntimeError",
        "message": "Baseten lifecycle failed; exception details omitted for credential safety",
    }


def test_provisioning_failure_cleans_every_run_under_the_recorded_session(tmp_path: Path):
    _write_prepared_dataset(tmp_path)
    service = FakeService(FakeTrainer())

    def fail_create(**kwargs):
        raise RuntimeError("trainer creation failed")

    service.create_lora_training_client = fail_create
    management = FakeManagement(
        session_runs=["session-run-2", "session-run-1"], inactive=[True, True]
    )
    provider = _provider(service, management)

    with pytest.raises(RuntimeError, match="trainer creation failed"):
        _train(provider, tmp_path)

    assert management.session_lookups == ["session-1"]
    assert management.deactivated == ["session-run-1", "session-run-2"]


def test_provisioning_failure_records_the_sessions_only_run(tmp_path: Path):
    _write_prepared_dataset(tmp_path)
    service = FakeService(FakeTrainer())

    def fail_create(**kwargs):
        raise RuntimeError("Trainer deployment d1 entered terminal-failure state 'FAILED'")

    service.create_lora_training_client = fail_create
    management = FakeManagement(session_runs=["session-run-1"], inactive=[True])

    with pytest.raises(
        baseten.BasetenRuntimeError,
        match="provisioning failed: Trainer deployment d1 entered terminal-failure",
    ):
        _train(_provider(service, management), tmp_path)

    state = json.loads((tmp_path / "run" / "run-state.json").read_text())
    result = json.loads((tmp_path / "run" / "result.json").read_text())
    assert state["baseten_run_id"] == result["baseten_run_id"] == "session-run-1"
    assert state["active_seconds"] is None


@pytest.mark.parametrize(
    ("status", "headers", "expected"),
    [
        (429, {"Retry-After": "30"}, "Baseten has no capacity to provision this trainer "
         "(HTTP 429): no H100:4 capacity; retry after 30s"),
        (429, {}, "Baseten has no capacity to provision this trainer "
         "(HTTP 429): no H100:4 capacity; retry later"),
        (403, {}, "Baseten refused to create the trainer (HTTP 403): no H100:4 capacity"),
    ],
)
def test_trainer_creation_http_errors_repeat_basetens_reason(
    tmp_path: Path, status, headers, expected
):
    import httpx2 as httpx

    _write_prepared_dataset(tmp_path)
    service = FakeService(FakeTrainer())
    request = httpx.Request("POST", "https://api.baseten.co/v1/loops/trainers")
    response = httpx.Response(
        status, json={"detail": "no H100:4 capacity"}, headers=headers, request=request
    )

    def fail_create(**kwargs):
        raise httpx.HTTPStatusError("HTTP error", request=request, response=response)

    service.create_lora_training_client = fail_create
    management = FakeManagement(session_runs=[], inactive=[])

    with pytest.raises(baseten.BasetenRuntimeError) as failure:
        _train(_provider(service, management), tmp_path)

    assert str(failure.value) == expected
    assert "api.baseten.co" not in str(failure.value)
    assert isinstance(failure.value.__cause__, httpx.HTTPStatusError)


def test_primary_and_cleanup_failures_remain_visible_together(tmp_path: Path):
    _write_prepared_dataset(tmp_path)
    trainer = FakeTrainer()
    trainer.forward_backward = lambda batch: (_ for _ in ()).throw(
        ValueError("primary failed")
    )
    management = FakeManagement(inactive=[True])
    management.deactivate_run = lambda run_id: (_ for _ in ()).throw(
        RuntimeError("cleanup failed")
    )
    provider = _provider(FakeService(trainer), management)

    with pytest.raises(BaseExceptionGroup) as captured:
        _train(provider, tmp_path)

    assert any(isinstance(error, ValueError) for error in captured.value.exceptions)
    assert any(isinstance(error, RuntimeError) for error in captured.value.exceptions)
    assert (
        "baseten loops run deactivate --run-id baseten-run-1 --yes"
        in str(captured.value)
    )


def test_unconfirmed_deactivation_surfaces_the_exact_manual_command():
    management = FakeManagement(inactive=[False] * 12)

    with pytest.raises(
        baseten.BasetenRuntimeError,
        match=r"baseten loops run deactivate --run-id stuck-run --yes",
    ):
        baseten.deactivate_identity(
            run_id="stuck-run",
            session_id="session-1",
            management=management,
            sleeper=lambda seconds: None,
        )


@pytest.mark.parametrize("failure", [TimeoutError("poll timed out"), RuntimeError("poll failed")])
def test_raised_poll_failures_surface_the_exact_manual_command(failure):
    management = FakeManagement(inactive=[])
    management.run_is_inactive = lambda run_id: (_ for _ in ()).throw(failure)

    with pytest.raises(
        baseten.BasetenRuntimeError,
        match=r"baseten loops run deactivate --run-id stuck-run --yes",
    ):
        baseten.wait_for_run_inactive(
            "stuck-run",
            management=management,
            sleeper=lambda seconds: None,
        )


def test_raised_deactivation_failure_surfaces_the_exact_manual_command():
    management = FakeManagement(inactive=[True])
    management.deactivate_run = lambda run_id: (_ for _ in ()).throw(
        RuntimeError("management failed")
    )

    with pytest.raises(
        baseten.BasetenRuntimeError,
        match=r"baseten loops run deactivate --run-id stuck-run --yes",
    ):
        baseten.deactivate_identity(
            run_id="stuck-run",
            session_id="session-1",
            management=management,
            sleeper=lambda seconds: None,
        )


def test_cleanup_auth_failure_for_a_known_run_surfaces_the_manual_command(
    monkeypatch: pytest.MonkeyPatch,
):
    monkeypatch.delenv("BASETEN_API_KEY", raising=False)

    with pytest.raises(
        baseten.BasetenRuntimeError,
        match=r"baseten loops run deactivate --run-id stuck-run --yes",
    ):
        baseten.deactivate_identity(
            run_id="stuck-run",
            session_id="session-1",
            sleeper=lambda seconds: None,
        )


@pytest.mark.parametrize("failure_kind", ["http-503", "server-shutdown"])
def test_forward_only_validation_retries_transient_failure(tmp_path: Path, failure_kind: str):
    from baseten.loops import ServerShutdownError

    failure = (
        urllib.error.HTTPError("fake", 503, "unavailable", {}, None)
        if failure_kind == "http-503" else ServerShutdownError("server is shutting down")
    )
    _write_prepared_dataset(tmp_path)
    trainer = FakeTrainer(validation_losses=[1.0])
    original_forward = trainer.forward
    calls = 0
    sleeps: list[float] = []

    def transient_forward(batch, loss):
        nonlocal calls
        calls += 1
        if calls == 1:
            raise failure
        return original_forward(batch, loss)

    trainer.forward = transient_forward
    provider = _provider(
        FakeService(trainer), FakeManagement(inactive=[True]), sleeper=sleeps.append,
    )

    _train(provider, tmp_path, baseten.BasetenSFTSettings(max_epochs=1))

    assert calls == 2
    assert sleeps == [1.0]


@pytest.mark.parametrize("operation", ["forward_backward", "optim_step"])
def test_gradient_mutations_are_never_retried_after_transient_errors(
    tmp_path: Path, operation: str
):
    _write_prepared_dataset(tmp_path)
    trainer = FakeTrainer()
    calls = 0

    def transient_failure(*args):
        nonlocal calls
        calls += 1
        raise urllib.error.HTTPError("fake", 503, "unavailable", {}, None)

    setattr(trainer, operation, transient_failure)
    provider = _provider(FakeService(trainer), FakeManagement(inactive=[True]))

    with pytest.raises(urllib.error.HTTPError):
        _train(provider, tmp_path, baseten.BasetenSFTSettings(max_epochs=1))

    assert calls == 1


def test_validation_loss_is_weighted_by_active_target_tokens(tmp_path: Path):
    _write_prepared_dataset(tmp_path)
    trainer = FakeTrainer(validation_losses=[1.0, 3.0])

    def forward(batch, loss):
        value = next(trainer.validation_losses)
        active_tokens = sum(len(datum.model_input.to_ints()) for datum in batch)
        return FakeFuture(
            SimpleNamespace(loss=value, metrics={"active_tokens": active_tokens})
        )

    trainer.forward = forward

    def render(row, model, **kwargs):
        index = int(row["_source"]["example_id"].split("-")[-1])
        return [_datum(10 if index == 99 else 1)]

    provider = _provider(
        FakeService(trainer),
        FakeManagement(inactive=[True]),
        render_fn=render,
    )
    settings = replace(
        baseten.BasetenSFTSettings(), max_epochs=1, microbatch_token_budget=10
    )

    result = _train(provider, tmp_path, settings)

    assert result["epochs"][0]["validation_loss"] == pytest.approx(39 / 19)


def test_render_row_shifts_assistant_loss_tokens(monkeypatch: pytest.MonkeyPatch):
    _install_renderer_output(monkeypatch, [10, 20, 30, 40, 50], [0, 0, 1, 1, 0])

    datum = baseten.render_row(
        _row(), _model(), loops_types=FAKE_LOOPS_TYPES, renderer=object()
    )[0]

    assert datum.model_input.to_ints() == [10, 20, 30, 40]
    assert datum.loss_fn_inputs["target_tokens"].data == [-100, 30, 40, -100]
    assert datum.loss_fn_inputs["weights"].data == [0.0, 1.0, 1.0, 0.0]


def test_render_row_loads_the_selected_native_renderer(
    monkeypatch: pytest.MonkeyPatch,
):
    rendering_calls = []

    def render(row, model, **kwargs):
        rendering_calls.append((row, model, kwargs))
        return SimpleNamespace(token_ids=[10, 20, 30], token_weights=[0, 0, 1])

    _install_renderer_output(monkeypatch, render=render)
    calls = []
    renderer = object()
    monkeypatch.setattr(
        baseten, "load_training_renderer",
        lambda model: calls.append(model) or renderer,
    )
    model = _model()
    row = _row()
    baseten.render_row(row, model, loops_types=FAKE_LOOPS_TYPES)

    assert calls == [model]
    assert rendering_calls == [(row, model, {
        "renderer": renderer, "include_loss_mask": True, "reduction": "none",
    })]


def test_render_row_enforces_the_selected_model_context_limit(
    monkeypatch: pytest.MonkeyPatch,
):
    _install_renderer_output(monkeypatch, [10, 20, 30], [0, 0, 1])
    model = replace(
        _model(), renderer="hf_assistant", max_seq_len=3,
        trainer_max_seq_len=None, thinking_trace_history_mode="",
    )

    accepted = baseten.render_row(
        _row(), model, loops_types=FAKE_LOOPS_TYPES, renderer=object()
    )

    assert accepted[0].model_input.to_ints() == [10, 20]
    assert accepted[0].loss_fn_inputs["target_tokens"].data == [-100, 30]
    _install_renderer_output(monkeypatch, [10, 20, 30, 40], [0, 0, 1, 1])
    with pytest.raises(baseten.BasetenDataError, match="3.*token"):
        baseten.render_row(
            _row(), model, loops_types=FAKE_LOOPS_TYPES, renderer=object()
        )


def test_render_row_preserves_tool_declarations_and_masks_role_boundaries():
    calls = []

    def render(messages, *, tools, final_target):
        calls.append({"messages": messages, "tools": tools, "final_target": final_target})
        return [SimpleNamespace(token_ids=[1, 2, 3, 4], token_weights=[0, 0, 1, 1])]

    row = _row()
    row["messages"] = [
        {"role": "system", "content": "You may use tools."},
        {"role": "user", "content": "Find the temperature."},
        {"role": "assistant", "tool_calls": [{"id": "call-1", "type": "function"}]},
        {"role": "tool", "tool_call_id": "call-1", "content": "72"},
        {"role": "assistant", "content": "It is 72 degrees."},
    ]
    bound_row(row)
    datums = baseten.render_row(row, _model(), loops_types=FAKE_LOOPS_TYPES,
                               renderer=SimpleNamespace(render=render))
    assert calls == [{"messages": row["messages"][:end], "tools": row["tools"], "final_target": True}
                     for end in (3, 5)]
    assert len(datums) == 2
    for datum in datums:
        assert datum.loss_fn_inputs["target_tokens"].data == [-100, 3, 4]
        assert datum.loss_fn_inputs["weights"].data == [0.0, 1.0, 1.0]


@pytest.mark.parametrize("limit", [131_072, 262_144])
def test_render_row_enforces_selected_token_ceiling_without_truncation(
    monkeypatch: pytest.MonkeyPatch, limit: int,
):
    model = replace(_model(), max_seq_len=limit, trainer_max_seq_len=limit)
    _install_renderer_output(monkeypatch, list(range(limit)), [0] * (limit - 1) + [1])

    accepted = baseten.render_row(
        _row(), model, loops_types=FAKE_LOOPS_TYPES, renderer=object()
    )

    assert len(accepted) == 1
    assert len(accepted[0].model_input.to_ints()) == limit - 1

    _install_renderer_output(monkeypatch, list(range(limit + 1)), [0] * limit + [1])
    with pytest.raises(baseten.BasetenDataError, match=f"{limit:,}"):
        baseten.render_row(
            _row(), model, loops_types=FAKE_LOOPS_TYPES, renderer=object()
        )


def test_pack_microbatches_is_deterministic_and_never_exceeds_its_budget():
    datums = [_datum(length) for length in [70, 40, 30, 20]]

    batches = baseten.pack_microbatches(datums, token_budget=100)

    assert [[len(item.model_input.to_ints()) for item in batch] for batch in batches] == [
        [70],
        [40, 30, 20],
    ]


def test_pack_microbatches_rejects_a_datum_over_the_token_budget():
    with pytest.raises(baseten.BasetenDataError, match="exceeds.*token budget"):
        baseten.pack_microbatches([_datum(101)], token_budget=100)


def test_accumulation_groups_target_32_examples_and_flush_final_partial_group():
    batches = [[_datum(10) for _ in range(10)], [_datum(10) for _ in range(10)], [_datum(10) for _ in range(12)], [_datum(10) for _ in range(3)]]

    groups = baseten.plan_accumulation_groups(batches, effective_batch_size=32)

    assert [[len(batch) for batch in group] for group in groups] == [[10, 10, 12], [3]]


def test_accumulation_groups_split_microbatches_to_honor_the_effective_batch_cap():
    batches = [[_datum(10) for _ in range(20)], [_datum(10) for _ in range(20)]]

    groups = baseten.plan_accumulation_groups(batches, effective_batch_size=32)

    assert [[len(batch) for batch in group] for group in groups] == [[20, 12], [8]]
    assert all(sum(len(batch) for batch in group) <= 32 for group in groups)


def test_accumulation_groups_split_one_oversized_microbatch_in_order():
    input_batch = [_datum(10, source_id=index) for index in range(35)]

    groups = baseten.plan_accumulation_groups([input_batch], effective_batch_size=32)

    assert [[len(batch) for batch in group] for group in groups] == [[32], [3]]
    assert [[item.source_id for batch in group for item in batch] for group in groups] == [
        list(range(32)),
        [32, 33, 34],
    ]
    assert all(sum(len(batch) for batch in group) <= 32 for group in groups)


def _install_renderer_output(monkeypatch: pytest.MonkeyPatch, tokens=None, weights=None, render=None) -> None:
    if render is None:
        def render(*args, **kwargs):
            return SimpleNamespace(token_ids=tokens, token_weights=weights)

    def render_row_tokens(*args, **kwargs):
        result = render(*args, **kwargs)
        return result if isinstance(result, list) else [result]

    monkeypatch.setattr(baseten, "render_row_tokens", render_row_tokens)


def _row() -> dict:
    return bound_row({
        "messages": [{"role": "user", "content": "Hello"},
                     {"role": "assistant", "content": "Hi"}],
        "tools": [{"type": "function", "function": {"name": "lookup", "parameters": {}}}],
        "_source": {"example_id": "example-1", "source_scope": "thread", "source_scope_id": "thread-1"},
    })


def _model() -> ModelSpec:
    return replace(baseten.DEFAULT_MODEL, tokenizer_revision="revision")


def _datum(length: int, source_id: int | None = None) -> FakeDatum:
    return FakeDatum(
        model_input=FakeModelInput.from_ints(list(range(length))),
        loss_fn_inputs={},
        source_id=source_id,
    )


def _write_raw_dataset(root: Path, *, count: int) -> None:
    raw = root / "raw"
    raw.mkdir()
    examples = [
        {
            "id": f"example-{index}",
            "inputs": {"messages": [
                {"role": "human", "content": f"question {index}"},
                {"role": "ai", "content": f"answer {index}"},
            ]},
            "outputs": None,
            "metadata": {
                "source_scope": "thread", "source_scope_id": f"thread-{index}",
                "trajectory_format": "messages",
                "conversation_scope": "root",
            },
        }
        for index in range(count)
    ]
    (raw / "examples.json").write_text(json.dumps(examples))
    (raw / "dataset-export.json").write_text(json.dumps([
        {"inputs": item["inputs"], "outputs": item["outputs"]} for item in examples
    ]))
    (raw / "dataset.json").write_text(json.dumps({
        "id": "dataset-id", "name": "alternate-model-test", "example_count": count,
    }))

    from tests.test_example_tools import write_empty_tool_snapshot
    write_empty_tool_snapshot(root, examples)


def _write_prepared_dataset(root: Path, *, model: ModelSpec | None = None, max_context_tokens: int = 135_590) -> None:
    prepared = root / "prepared"
    prepared.mkdir()
    # Older prepared artifacts retain their recorded 131K trainer limit.
    model = model or replace(baseten.DEFAULT_MODEL, trainer_max_seq_len=131_072)
    manifest = {
        "schema_version": 2, "target_policy": "each_assistant_once",
        "langsmith": {
            "workspace_id": "workspace-id",
            "dataset_id": "dataset-id",
            "examples": 100,
        },
        "split": {"train": 90, "validation": 10, "test": 0},
        "model": model.__dict__,
        "provider": {
            "name": "baseten",
            "renderer": model.renderer,
            "tokenizer_revision": model.tokenizer_revision,
        },
        "audit": {"max_context_tokens": max_context_tokens},
        "source_examples_sha256": "a" * 64,
    }
    (prepared / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    rows = []
    for index in range(100):
        row = _row()
        row["_source"] = {
            "example_id": f"example-{index}",
            "source_scope": "thread", "source_scope_id": f"thread-{index}",
        }
        rows.append(json.dumps(row))
    (prepared / "train.jsonl").write_text("\n".join(rows[:90]) + "\n", encoding="utf-8")
    (prepared / "validation.jsonl").write_text(
        "\n".join(rows[90:]) + "\n", encoding="utf-8"
    )
    (prepared / "test.jsonl").write_text("", encoding="utf-8")


def _provider(service: FakeService, management: FakeManagement, **overrides):
    def service_factory(**kwargs):
        service.service_client_calls.append(kwargs)
        return service

    arguments = {
        "capability_resolver": lambda model, length: baseten.BasetenModelCapability(
            model, length
        ),
        "service_factory": service_factory,
        "management": management,
        "loops_types": FAKE_LIFECYCLE_TYPES,
        "render_fn": lambda row, model, **kwargs: [_datum(1)],
        "renderer_factory": lambda model: object(),
        "sleeper": lambda seconds: None,
    }
    arguments.update(overrides)
    return baseten.BasetenProvider(**arguments)


def _train(provider, root, settings=None, *, run_id="approved-run", init_from_checkpoint=None):
    return provider.train(
        root,
        root / "run",
        run_id,
        baseten.BasetenSFTSettings() if settings is None else settings,
        confirm=True,
        init_from_checkpoint=init_from_checkpoint,
    )
