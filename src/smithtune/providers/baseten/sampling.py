"""Fixed-checkpoint replay through owned Baseten Loops samplers."""

from __future__ import annotations

import json
import math
import os
import re
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Any

from smithtune.artifacts import _json_dump, _load_json, _utc_now
from smithtune.capabilities import open_without_redirects
from smithtune.providers.base import PipelineError
from smithtune.providers.baseten import client_info, require_api_key
from smithtune.run_artifacts import load_checkpoint_context, require_matching_base_model, validation_at_step
from smithtune.rendering import load_training_renderer


API_ROOT = "https://api.baseten.co"
# Serverless samplers share one Loops host instead of a per-deployment endpoint.
SERVERLESS_SAMPLER_HOST = "loops.baseten.co"
SERVERLESS = "serverless"
DEDICATED = "dedicated"
_CHECKPOINT = re.compile(r"bt://loops:([A-Za-z0-9_-]+)/sampler_weights/([A-Za-z0-9_.-]+)")


def _resource_id(value: Any) -> str:
    if not isinstance(value, str) or re.fullmatch(r"[A-Za-z0-9_-]+", value) is None:
        raise PipelineError("Baseten returned an invalid resource ID; inspect sampler.json")
    return value


def _capacity(created: dict) -> str:
    """Classify without validating, so cleanup knows the path even for a bad response."""
    # Baseten returns no model or deployment for a sampler on shared capacity.
    if created.get("model_id") is None and created.get("deployment_id") is None:
        return SERVERLESS
    return DEDICATED


def _control_path(resource: dict) -> str:
    """Return the route whose status shows the sampler stopped.

    A receipt without a capacity is dedicated, because it was written before Smithtune
    supported serverless samplers.
    """
    if resource.get("capacity") == SERVERLESS:
        return f"/v1/loops/samplers/{_resource_id(resource.get('id'))}"
    model_id = _resource_id(resource.get("model_id"))
    return f"/v1/models/{model_id}/deployments/{_resource_id(resource.get('deployment_id'))}"


def _reports_inactive(resource: dict, response: dict) -> bool:
    if resource.get("capacity") == SERVERLESS:
        sampler = response.get("sampler")
        if not isinstance(sampler, dict) or not isinstance(sampler.get("status"), dict):
            return False
        return sampler.get("id") == resource["id"] and sampler["status"].get("name") == "INACTIVE"
    return (response.get("id") == resource["deployment_id"] and response.get("model_id") == resource["model_id"]
            and response.get("status") == "INACTIVE")


def checkpoint_from_run(data_dir: Path, run_dir: Path, *, step: int | None = None) -> tuple[Any, str]:
    model, plan, result = load_checkpoint_context(data_dir, run_dir, provider="baseten")
    if not isinstance(plan, dict) or not isinstance(result, dict) or any(
        item.get("provider") != "baseten" for item in (plan, result)
    ):
        raise PipelineError("Baseten evaluation requires a completed Baseten training run")
    if step is None:
        checkpoint = result.get("best_sampler_weights_uri")
    else:
        checkpoint = validation_at_step(run_dir, step).get("sampler_weights_uri")
        if checkpoint is None:
            raise PipelineError(f"step {step} saved no sampler weights; train with --sampler-checkpoints all "
                                "to evaluate checkpoints other than the best")
    match = _CHECKPOINT.fullmatch(checkpoint) if isinstance(checkpoint, str) else None
    if not match or match[1] != result.get("baseten_run_id"):
        raise PipelineError("Baseten evaluation requires the saved best sampler checkpoint in --run-dir")
    require_matching_base_model(model, plan, provider_label="Baseten")
    return model, checkpoint


def _request(method: str, path: str, body: dict | None = None) -> dict:
    """Control-plane writes are attempted once; ambiguous outcomes need reconciliation."""
    key = require_api_key().strip()
    request = urllib.request.Request(
        API_ROOT + path, method=method,
        data=json.dumps(body).encode() if body is not None else None,
        headers={"Authorization": f"Api-Key {key}", "Content-Type": "application/json", "Accept": "application/json",
                 "User-Agent": client_info()},
    )
    try:
        with open_without_redirects(request, timeout=300 if method == "POST" else 60) as response:
            payload = response.read()
            result = json.loads(payload) if payload else {}
    except urllib.error.HTTPError as exc:
        raise PipelineError(f"Baseten sampler control request failed: HTTP {exc.code}; inspect sampler.json") from None
    except (OSError, ValueError):
        raise PipelineError("Baseten sampler control request failed; write outcome may be unknown; inspect sampler.json") from None
    if not isinstance(result, dict):
        raise PipelineError("Baseten sampler control response is not an object; inspect sampler.json")
    return result


class _SamplerService:
    def __init__(self):
        require_api_key()
        if any(name.startswith("LOOPS_REUSE_") for name in os.environ):
            raise PipelineError("Baseten replay rejects Loops resource-reuse overrides")
        if os.environ.get("LOOPS_BASE_URL", API_ROOT).rstrip("/") != API_ROOT:
            raise PipelineError("Baseten replay requires the standard Baseten API URL")
        self.root = "/v1/loops"
        team_name = os.environ.get("LOOPS_TEAM")
        if team_name:
            teams = _request("GET", "/v1/teams").get("teams", [])
            matches = [team for team in teams if isinstance(team, dict) and team.get("name") == team_name]
            if len(matches) != 1:
                raise PipelineError("LOOPS_TEAM must identify exactly one Baseten team")
            self.root = f"/v1/teams/{_resource_id(matches[0].get('id'))}/loops"

    def validate_checkpoint(self, checkpoint: str, base_model: str) -> None:
        match = _CHECKPOINT.fullmatch(checkpoint)
        assert match is not None
        response = _request("GET", "/v1/loops/checkpoints?" + urllib.parse.urlencode({"checkpoint_path": checkpoint}))
        values = response.get("checkpoints")
        if not isinstance(values, list) or len(values) != 1 or not isinstance(values[0], dict):
            raise PipelineError("Baseten must return exactly one checkpoint for the saved sampler URI")
        value = values[0]
        if (value.get("run_id") != match[1] or value.get("checkpoint_id") != match[2]
                or value.get("target") != "sampler" or value.get("base_model") != base_model
                or value.get("sync_status") not in (None, "COMPLETE")):
            raise PipelineError("Baseten sampler checkpoint metadata differs from the saved run or is still syncing")

    def create_session(self) -> str:
        return _resource_id(_request("POST", self.root + "/sessions").get("session", {}).get("id"))

    def create_sampler(self, body: dict) -> dict:
        return _request("POST", self.root + "/samplers", body).get("sampler", {})

    def connect(self, resource: dict, model, session_id: str, ready_timeout: float):
        from baseten.loops.sampling_client import SamplingClient, deployment_from_sampler

        url = urllib.parse.urlsplit(resource.get("base_url", ""))
        trusted_host = (url.hostname == SERVERLESS_SAMPLER_HOST if resource["capacity"] == SERVERLESS
                        else bool(url.hostname) and url.hostname.endswith(".api.baseten.co"))
        if (url.scheme != "https" or not trusted_host
                or url.username or url.password or url.port not in (None, 443) or url.query or url.fragment):
            raise PipelineError("Baseten returned an invalid sampler URL; inspect sampler.json")
        return SamplingClient(
            api_key=os.environ["BASETEN_API_KEY"], client_info=client_info(), base_model=model.base_model,
            deployment=deployment_from_sampler(resource, API_ROOT),
            sampler_id=resource["id"], session_id=session_id,
            checkpoint_path=resource.get("checkpoint"), ready_timeout=ready_timeout,
        )

    def deactivate(self, resource: dict) -> None:
        path = _control_path(resource)
        _request("POST", path + "/deactivate")
        deadline = time.monotonic() + 120
        while True:
            if _reports_inactive(resource, _request("GET", path)):
                return
            if time.monotonic() >= deadline:
                raise PipelineError("Baseten sampler deactivation has not reached INACTIVE")
            time.sleep(2)

    def is_inactive(self, resource: dict) -> bool:
        return _reports_inactive(resource, _request("GET", _control_path(resource)))


class BasetenReplaySampler:
    """Own two standalone samplers; never restore or publish trainer weights."""

    def __init__(self, model, checkpoint: str, output_dir: Path, *, ready_timeout: float = 3600, service=None):
        if model.provider != "baseten" or not isinstance(checkpoint, str) or not _CHECKPOINT.fullmatch(checkpoint):
            raise PipelineError("Baseten replay requires a saved sampler checkpoint and its Baseten model")
        if not math.isfinite(ready_timeout) or ready_timeout <= 0:
            raise PipelineError("sampler readiness timeout must be positive and finite")
        self.model = model
        self.checkpoint = checkpoint
        self.output_dir = output_dir
        self.ready_timeout = ready_timeout
        self.service = service
        self._check_previous_receipt()
        self.renderer = load_training_renderer(model)
        self._samplers: dict[str, Any] = {}
        from smithtune.providers.baseten.sampling_formats import PARSING_VERSION

        self.config = {"parsing_version": PARSING_VERSION, "provider": "baseten", "serving_mode": "sampler", "checkpoint": checkpoint,
                       "base_model": model.base_model, "max_seq_len": model.max_seq_len,
                       "tokenizer_revision": model.tokenizer_revision, "template_sha256": model.template_sha256,
                       "rendering_version": model.rendering_version, "renderer": model.renderer}
        self.receipt: dict[str, Any] = {}

    def _save(self):
        _json_dump(self.output_dir / "sampler.json", self.receipt)

    def _check_previous_receipt(self):
        path = self.output_dir / "sampler.json"
        if not path.exists():
            return
        previous = _load_json(path)
        if isinstance(previous, dict) and previous.get("status") == "closed":
            return
        resources = previous.get("resources") if isinstance(previous, dict) else None
        if not isinstance(resources, list) or not resources or any(not isinstance(resource, dict) for resource in resources):
            raise PipelineError(f"previous Baseten sampler resources need reconciliation; inspect {path} before retrying")
        for resource in resources:
            try:
                _control_path(resource)
            except PipelineError:
                raise PipelineError(f"previous Baseten sampler creation needs reconciliation; inspect {path} and its session ID before retrying") from None
        service = self.service or _SamplerService()
        if not all(service.is_inactive(resource) for resource in resources):
            raise PipelineError(f"previous Baseten sampler resources need reconciliation; inspect {path} and its cleanup commands before retrying")

    def __enter__(self):
        # Recheck under the evaluator's output lock before replacing the receipt.
        self._check_previous_receipt()
        self.service = self.service or _SamplerService()
        self.service.validate_checkpoint(self.checkpoint, self.model.base_model)
        self.receipt = {**self.config, "started_at_utc": _utc_now(), "status": "starting", "resources": []}
        self._save()
        try:
            self.receipt["session_id"] = self.service.create_session()
            self._save()
            for identity, options in (
                (self.checkpoint, {"model_path": self.checkpoint}),
                (self.model.base_model, {"base_model": self.model.base_model}),
            ):
                resource = {"identity": identity, "status": "create_outcome_unknown"}
                self.receipt["resources"].append(resource)
                self._save()
                created = self.service.create_sampler({"session_id": self.receipt["session_id"],
                                                       "max_seq_length": self.model.max_seq_len, **options})
                # Save returned identities before validating unrelated response fields,
                # constructing SDK clients, or waiting for paid capacity to become ready.
                if isinstance(created, dict):
                    for field in ("id", "model_id", "deployment_id", "base_url"):
                        if field in created:
                            resource[field] = created[field]
                    resource["capacity"] = _capacity(created)
                self._save()
                resource["cleanup_command"] = (
                    'curl --fail-with-body -X POST -H "Authorization: Api-Key $BASETEN_API_KEY" '
                    f"{API_ROOT}{_control_path(resource)}/deactivate"
                )
                self._save()
                _resource_id(resource.get("id"))
                resource.update(status="starting", owned=True, checkpoint=options.get("model_path"))
                self._save()
                print(f"Baseten placed the sampler for {identity} on {resource['capacity']} capacity.", file=sys.stderr)
                sampler = self.service.connect(resource, self.model, self.receipt["session_id"], self.ready_timeout)
                self._samplers[identity] = sampler
                sampler.ensure_ready(self.ready_timeout)
                resource["status"] = "active"
                self._save()
            self.receipt["status"] = "running"
            self._save()
            return self.checkpoint
        except BaseException:
            self._cleanup()
            raise

    def _cleanup(self):
        failures = []
        for resource in reversed(self.receipt.get("resources", [])):
            sampler = self._samplers.pop(resource["identity"], None)
            if sampler is not None:
                try:
                    sampler.close()
                except BaseException as exc:
                    failures.append(type(exc).__name__)
            try:
                # Valid IDs remain usable for cleanup even if creation returned a
                # malformed sampler URL or ID and full receipt validation failed.
                _control_path(resource)
                self.service.deactivate(resource)
                resource["status"] = "inactive"
            except BaseException as exc:
                resource["status"] = "cleanup_required"
                failures.append(type(exc).__name__)
        self.receipt.update(status="cleanup_required" if failures else "closed", closed_at_utc=_utc_now())
        self._save()
        if failures:
            raise PipelineError(
                f"Baseten sampler cleanup needs attention; charges may continue. Inspect {self.output_dir / 'sampler.json'} "
                "and run its recorded cleanup commands; reconcile unknown creates using the saved session ID."
            )

    def __exit__(self, exc_type, exc, tb):
        self._cleanup()

    def generate(self, model, messages, max_tokens, json_mode=False, request_contract=None):
        from baseten.loops import ModelInput, SamplingParams
        from smithtune.providers.baseten.sampling_formats import parse_completion, stop_sequences

        if model not in self._samplers or json_mode:
            raise PipelineError("Baseten replay can sample only its checkpoint and matching base model")
        if type(max_tokens) is not int or max_tokens < 1:
            raise PipelineError("max output tokens must be positive")
        tools = list(request_contract.tools) if request_contract is not None else []
        tokens = self.renderer.prompt_tokens(messages, tools=tools)
        if len(tokens) + max_tokens > self.model.max_seq_len:
            raise PipelineError("replay prompt and output budget exceed model context limit")
        response = self._samplers[model].sample(
            prompt=ModelInput.from_ints(tokens), num_samples=1,
            sampling_params=SamplingParams(max_tokens=max_tokens, temperature=0, stop=stop_sequences(self.renderer, self.model)),
        )
        if len(response.sequences or []) != 1:
            raise PipelineError("Baseten sampler returned no unique completion")
        sequence = response.sequences[0]
        output = list(sequence.tokens or [])
        candidate = parse_completion(self.renderer, self.model, output, sequence.stop_reason, tools=tools)
        candidate.setdefault("sampling", {}).update(
            session_id=self.receipt["session_id"], checkpoint=self.checkpoint if model == self.checkpoint else None,
            prompt_tokens=len(tokens), output_tokens=len(output),
        )
        return candidate
