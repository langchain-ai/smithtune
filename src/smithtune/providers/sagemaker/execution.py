"""Validated SageMaker compute, image and storage configuration; no allocation."""
from __future__ import annotations

from dataclasses import dataclass
import math
from pathlib import Path
import re
from urllib.parse import urlsplit

from smithtune.artifacts import _load_json
from smithtune.providers.base import PipelineError


def split_s3_uri(uri: str) -> tuple[str, str]:
    parsed = urlsplit(uri)
    if (parsed.scheme != "s3" or not re.fullmatch(r"[a-z0-9][a-z0-9.-]{1,61}[a-z0-9]", parsed.netloc)
            or parsed.query or parsed.fragment or not parsed.path.strip("/")
            or any(part in {".", "..", ""} for part in parsed.path.strip("/").split("/"))):
        raise PipelineError("s3_prefix must be s3://bucket/nonempty-prefix without query or traversal")
    return parsed.netloc, parsed.path.strip("/")


@dataclass(frozen=True)
class AWSInstancePreference:
    instance_type: str
    hourly_rate_usd: float


def _validate_instance_type(value) -> None:
    # Families may carry a suffix such as ml.p6-b300 or ml.p6e-gb200.
    if not isinstance(value, str) or not re.fullmatch(r"ml\.(?:g|p|m|c|r)[a-z0-9]+(?:-[a-z0-9]+)?\.[a-z0-9]+", value):
        raise PipelineError("choose an explicit SageMaker instance_type: a GPU family (ml.g*/ml.p*), or ml.m*/ml.c*/ml.r* for CPU pipeline tests")


def instance_is_gpu(instance_type: str) -> bool:
    return re.match(r"ml\.[gp]", instance_type) is not None


# Conservative per-card upper bounds, never aggregate a host's GPUs. Unknown
# families stay explicit experiments. These checks cannot prove context fit.
_GPU_MEMORY_UPPER_GIB = {
    "g4dn": 16, "g5": 24, "g6": 24, "g6e": 48, "g7": 32, "g7e": 96,
    "p2": 12, "p3": 16, "p3dn": 32, "p4d": 40, "p4de": 80, "p5": 80,
}


def validate_weight_fit(instance: str, model: str, weight_gib: float | None) -> None:
    memory = _GPU_MEMORY_UPPER_GIB.get(instance.split(".")[1])
    if memory is not None and weight_gib is not None and memory < weight_gib:
        raise PipelineError(f"{instance} cannot hold {model} BF16 weights on one GPU "
                            f"(at least {weight_gib} GiB before activations). Choose a higher-memory instance.")


def _validate_hourly_rate(value) -> None:
    if (isinstance(value, bool) or not isinstance(value, (int, float))
            or not math.isfinite(value) or value <= 0):
        raise PipelineError("hourly_rate_usd must be finite and positive")


@dataclass(frozen=True)
class AWSJobConfig:
    region: str
    role_arn: str
    training_image: str
    s3_prefix: str
    max_runtime_seconds: int
    instance_type: str | None = None
    instance_count: int = 1
    volume_size_gb: int = 100
    profile: str | None = None
    hourly_rate_usd: float | None = None
    subnets: tuple[str, ...] = ()
    security_group_ids: tuple[str, ...] = ()
    output_kms_key: str | None = None
    volume_kms_key: str | None = None
    instance_preferences: tuple[AWSInstancePreference, ...] = ()
    max_pending_seconds: int | None = None
    # Reserved capacity bought as a SageMaker training plan; the job runs inside its window.
    training_plan_arn: str | None = None
    # Keep the instance in a warm pool after the job ends so the next attempt starts on it. Billed until released.
    keep_alive_seconds: int | None = None
    # Allow an SSM shell into the running container.
    enable_remote_debug: bool = False

    def __post_init__(self) -> None:
        for name in ("subnets", "security_group_ids"):
            value = getattr(self, name)
            if isinstance(value, list):
                object.__setattr__(self, name, tuple(value))
        if isinstance(self.instance_preferences, (list, tuple)):
            try:
                preferences = tuple(AWSInstancePreference(**item) if isinstance(item, dict) else item
                                    for item in self.instance_preferences)
            except TypeError as exc:
                raise PipelineError("each instance preference needs instance_type and hourly_rate_usd") from exc
            object.__setattr__(self, "instance_preferences", preferences)

    def uses_gpu(self) -> bool:
        return all(instance_is_gpu(name) for name in self.instance_rates())

    def instance_rates(self) -> dict[str, float | None]:
        if self.instance_preferences:
            return {item.instance_type: item.hourly_rate_usd for item in self.instance_preferences}
        return {self.instance_type: self.hourly_rate_usd}

    @classmethod
    def read(cls, path: Path) -> AWSJobConfig:
        value = _load_json(path)
        if not isinstance(value, dict):
            raise PipelineError("AWS config must be a JSON object")
        try:
            config = cls(**value)
        except TypeError as exc:
            raise PipelineError("AWS config has missing or unknown fields; see docs/aws-training.md") from exc
        config.validate()
        return config

    def validate(self) -> None:
        if not isinstance(self.region, str) or not re.fullmatch(r"[a-z]{2}(?:-[a-z]+)+-\d", self.region):
            raise PipelineError("AWS config requires an explicit region")
        if not isinstance(self.role_arn, str) or not re.fullmatch(r"arn:aws(?:-us-gov|-cn)?:iam::\d{12}:role/[\w+=,.@/-]+", self.role_arn):
            raise PipelineError("AWS config requires an execution role ARN")
        image = re.fullmatch(
            r"\d{12}\.dkr\.ecr\.([a-z0-9-]+)\.amazonaws\.com(?:\.cn)?/[a-z0-9._/-]+@sha256:[a-f0-9]{64}",
            self.training_image if isinstance(self.training_image, str) else "",
        )
        if image is None or image.group(1) != self.region:
            raise PipelineError("training_image must be an ECR image pinned by digest in the job region")
        if not isinstance(self.s3_prefix, str):
            raise PipelineError("s3_prefix must be an S3 URI")
        split_s3_uri(self.s3_prefix)
        if not isinstance(self.instance_preferences, tuple) or len(self.instance_preferences) > 5:
            raise PipelineError("instance_preferences must be an ordered list of 1–5 GPU options")
        if self.instance_preferences:
            if self.instance_type is not None or self.hourly_rate_usd is not None:
                raise PipelineError("use either instance_type/hourly_rate_usd or instance_preferences, not both")
            for item in self.instance_preferences:
                if not isinstance(item, AWSInstancePreference):
                    raise PipelineError("each instance preference needs instance_type and hourly_rate_usd")
                _validate_instance_type(item.instance_type)
                _validate_hourly_rate(item.hourly_rate_usd)
            if len(self.instance_rates()) != len(self.instance_preferences):
                raise PipelineError("instance_preferences must not repeat an instance type")
            if len({instance_is_gpu(item.instance_type) for item in self.instance_preferences}) != 1:
                raise PipelineError("instance_preferences must be all GPU types or all CPU types")
            if self.max_pending_seconds is None:
                raise PipelineError("instance_preferences requires max_pending_seconds (AWS minimum: 1800)")
        else:
            _validate_instance_type(self.instance_type)
        # One instance until an engine profile allows more; runtime up to the default five-day account quota.
        for name, maximum in (("instance_count", 1), ("volume_size_gb", 16384), ("max_runtime_seconds", 432_000)):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int) or not 1 <= value <= maximum:
                raise PipelineError(f"{name} must be an integer in [1, {maximum}]; this worker is single-instance")
        if self.profile is not None and (not isinstance(self.profile, str) or not self.profile.strip()):
            raise PipelineError("profile must be a nonempty AWS profile name")
        if self.hourly_rate_usd is not None:
            _validate_hourly_rate(self.hourly_rate_usd)
        if self.max_pending_seconds is not None and (
            isinstance(self.max_pending_seconds, bool) or not isinstance(self.max_pending_seconds, int)
            or not 1800 <= self.max_pending_seconds <= 2_419_200
        ):
            raise PipelineError("max_pending_seconds must be an integer in [1800, 2419200] (28 days)")
        if self.training_plan_arn is not None:
            plan = re.fullmatch(r"arn:aws[a-z-]*:sagemaker:([a-z0-9-]+):(\d{12}):training-plan/[\w.-]+",
                                self.training_plan_arn if isinstance(self.training_plan_arn, str) else "")
            if plan is None or plan.group(1) != self.region or plan.group(2) != self.role_arn.split(":")[4]:
                raise PipelineError("training_plan_arn must be a SageMaker training plan in the job's region and account")
            if self.instance_preferences or not self.instance_type.startswith("ml.p"):
                raise PipelineError("a training plan needs one fixed ml.p* instance_type, the type the plan reserved")
        if self.keep_alive_seconds is not None and (
            isinstance(self.keep_alive_seconds, bool) or not isinstance(self.keep_alive_seconds, int)
            or not 1 <= self.keep_alive_seconds <= 3600
        ):
            raise PipelineError("keep_alive_seconds must be an integer in [1, 3600]; omit it for no warm pool")
        if not isinstance(self.enable_remote_debug, bool):
            raise PipelineError("enable_remote_debug must be true or false")
        for values, prefix in ((self.subnets, "subnet-"), (self.security_group_ids, "sg-")):
            if not isinstance(values, (list, tuple)) or any(
                not isinstance(value, str) or not re.fullmatch(prefix + r"[a-f0-9]+", value) for value in values
            ):
                raise PipelineError("invalid VPC subnet/security group IDs")
        if bool(self.subnets) != bool(self.security_group_ids):
            raise PipelineError("subnets and security_group_ids must be supplied together")
        for name in ("output_kms_key", "volume_kms_key"):
            value = getattr(self, name)
            if value is not None and (not isinstance(value, str) or not value.strip()):
                raise PipelineError(f"{name} must be a nonempty key reference")
