# Contributing

Use Python 3.12, uv, and Git. The Fireworks cookbook is pinned to its published
PyPI version in `pyproject.toml`. No source snapshot or fork is maintained here,
and there is no bootstrap step.

Provider-specific training, sampling, and deployment modules live under
`src/smithtune/providers/<provider>/`, with matching tests in `tests/<provider>/`.
Shared provider interfaces and validation scheduling stay in `providers/`.
Shared rendering stays in `src/smithtune/`; replay orchestration lives in
`src/smithtune/evaluation/replay.py`.

Each training plan declares `execution.requires_active_client` for its resolved
workflow. Detached launch requires this field to be `true`; resolve it from the
selected execution mode when an adapter offers multiple modes. Keep resource
receipts and recovery procedures in the provider integration. Shared controller
status reports local process health and discovers available run artifacts.
Adapters that intercept SIGTERM for cleanup raise the shared
`providers.base.TerminationRequested` so the controller records an interruption.

The experimental SageMaker adapter lives in `providers/sagemaker/`: `provider.py`
plans and submits Training Jobs, `execution.py` holds the explicit compute
settings, `artifacts.py` collects and verifies exports, `deployment.py` and
`monitoring.py` own the endpoint lifecycle and bounded waits, and `worker.py` is
the container entrypoint that maps SageMaker's filesystem paths onto the shared
worker. `smoke.py` and `benchmark.py` are experimental image entrypoints for
reload-only and context-sizing jobs, not CLI commands. The cloud-neutral recipe
is `training/hf_sft.py` with the default `training/trl_trainer.py` backend;
`training/worker.py` is its local-file CLI, `training/contracts.py` describes the
job, validates prepared bundles and exports, `training/evaluation.py` generates
replay answers inside the job, and `training/serving.py` is a pilot single-GPU
HTTP server. `providers/sagemaker/sampling.py` replays those saved answers
through the shared evaluation without serving resources. No AWS SDK calls belong in `training/`; a second cloud
adapter would stage files, submit and collect around the same worker.
Rendering for these providers goes through `rendering.uses_hf_renderer`, the same
native HF/TRL path Baseten uses; keep them aligned rather than adding a format.
Both worker backends use TRL's chunked next-token loss through its
`_patch_chunked_ce_lm_head` helper (a private API; keep TRL pinned and rerun
`tests/test_open_training_loss.py` when bumping it). Worker model profiles and
their pinned weight revisions live in `training/engines.py`. The resolver selects a recipe
by model and checks an optional engine pin. Update the matching worker and run
the offline AWS suite for any new recipe. Run `SMITHTUNE_TOKENIZER_TESTS=1 uv run --no-sync pytest tests/test_sagemaker_lfm.py tests/test_sagemaker_instruct.py`
to check native LiquidAI, Llama and Ministral tool-call round trips with the pinned assets. The `qwen3p5-0p8b-test` profile shares the 9B tokenizer
and exists only so the pipeline can run on CPU instances.

Install `--extra aws --extra aws-training` alongside `--extra test` to run the
mocked AWS and tiny CPU PEFT checks (`tests/test_sagemaker*.py` and
`tests/test_open_training_*.py`). They do not contact AWS or download model
weights, and they do not establish GPU memory, latency or full-size TRL parity;
`tests/test_open_training_serving.py` binds a loopback HTTP socket. See
[docs/aws-training.md](docs/aws-training.md) for the container contract and
[docs/open-training.md](docs/open-training.md) for the local-file input/export
contract.

`evaluation/langsmith.py` publishes versioned splits, saved replay predictions,
and judge feedback through the LangSmith SDK. Keep run and feedback IDs stable
across upload retries. Verify snapshots and create the experiments before paid
replay work. Publish saved action pairs in a separate worker; indexing and retries
must not block inference. Upload finished children and their feedback as actions
finish. Publish each conversation parent and its aggregate score only once all
selected actions are complete, rather than updating a partial parent. Release owned serving
resources before the final publication wait. Bounded publisher shutdown must
retain its output lock until any in-flight request returns. Tests marked
`sdk_integration` use an in-memory service boundary; other unit tests mock LangSmith I/O. Production
evaluation always verifies its dataset snapshot and publishes results.
Cover both sampler providers, endpoint cleanup, and saved-generation recovery
when changing this integration.

`providers/fireworks/training.py` keeps one session across epochs and optional
replay. `providers/fireworks/dedicated.py` adds pinned shape discovery, dedicated
LoRA lifecycle, and separate base/tuned replay deployments. Record owned IDs
before provisioning, check deletion failures, and test partial readiness cleanup. It uses the pinned cookbook's rendering, data loader, validation,
optimizer, and checkpoint helpers. `providers/fireworks/sampling.py` uses the official
Training API sampler and the same renderer for replay. When changing these
adapters, check checkpoint selection, session cleanup, tool parsing, and replay
recovery from saved generations.

`providers/baseten/sampling.py` uses the Loops sampler REST endpoint to save resource IDs
before the SDK readiness wait, then samples through `baseten-loops`. Closing the
SDK client does not release capacity: deactivate each owned sampler explicitly.
Requests send no scope, so Baseten chooses placement, which can be serverless.
A serverless sampler has no model or deployment ID, so its receipt and cleanup
use the sampler ID. Test serverless and dedicated samplers when changing either adapter.
`providers/lora_sft.py` holds the client-driven LoRA loop shared by Baseten Loops
and Tinker: microbatch packing, gradient accumulation, forward-only validation,
best-checkpoint pairing, and optional sampler saves at every validation. Providers
supply trainer operations that return a token-mean loss, plus provisioning, an
optional guard, and cleanup. Loops reports token-mean losses with a `-100` target
sentinel. Tinker reports `loss:sum` and indexes real target tokens, so its adapter
keeps zero-weight real tokens and scales each step's weights by the inverse of its
active target tokens. Tinker's operations return pending results: the loop submits
each step's `forward_backward` and `optim_step` requests, and the next step's,
before reading results, and finishes the current step before validation and
checkpoints. Tinker's SDK retries transient failures, so smithtune adds no retries
there; Baseten retries idempotent validation forwards itself. Run both providers'
tests when changing the shared loop.

`providers/tinker/` trains with the Tinker SDK's `ServiceClient` and samples saved
`tinker://…/sampler_weights/…` checkpoints through `create_sampling_client`.
Tinker serves samplers from its shared fleet, so replay owns no capacity; the
adapter only closes its session. Tinker renders, sets stop tokens, and parses
completions with tml-renderers (`tml_rendering.py`), using the renderer Tinker
recommends for each model. Smithtune still sets the loss weights: each assistant
target is rendered against its own completion prompt, and only that target is
weighted. Nemotron's thinking switch applies per agent turn: a target trains
with thinking on when any assistant message since the last user message has
reasoning, and replay follows the prepared reasoning policy.
Credentials go only to the standard Tinker API. No test contacts Tinker; a paid
smoke test is still needed after changing either adapter.

`providers/baseten/sampling_formats.py` parses the pinned official model formats without a
Fireworks renderer dependency. Test native-tokenizer roundtrips, malformed tool
calls, best-checkpoint identity, cleanup failures, and cached-generation resume
when changing either adapter. These offline checks do not replace a paid sampler
smoke test.

```bash
sfw uv sync --locked --extra test --python 3.12
uv run --no-sync smithtune --help
uv run --no-sync pytest
uv run --no-sync ruff check
```

To check the council runner:

```bash
sfw uv sync --locked --extra test --python 3.12
uv run --no-sync pytest tests/test_triage_agent.py tests/test_triage_coordinator.py tests/test_triage.py
```

Deep Agents, its OpenAI adapter, and Monty are pinned in the standard installation.
Tests use the actual coordinator graph with a deterministic local model. They
check skill loading, Python dispatch, bounded concurrency, one full-message
request per judge, provider context rejection, and resume.
Monty is the Pydantic project's MIT-licensed Python sandbox. Version 0.0.23
was checked against its source, PyPI metadata, and OSV on 2026-09-14; no published
advisories were returned. Code gets no host mounts or OS handlers. Only the
reviewed trace/task functions cross the sandbox boundary. The coordinator can dispatch bounded judge batches. Judges receive full
conversation messages and have no tools.
Provider transport tests replace HTTP requests at the service boundary; no
test uses paid inference or creates a live deployment.

For optional Bedrock council support:

```bash
sfw uv sync --locked --extra test --extra bedrock --python 3.12
uv run --no-sync pytest tests/test_bedrock.py tests/test_triage.py tests/test_triage_agent.py tests/test_triage_coordinator.py
```

The `bedrock` extra pins Boto3 and `langchain-aws`. Direct judges use Converse;
the Deep Agents runner uses `ChatBedrockConverse` for judges and coordinator
tool calls. Keep SDK retries disabled so the council's saved retry budget is
the only request retry loop. Clients retain SDK credential providers so role
and SSO credentials can refresh. Tests use Botocore Stubber and the real
coordinator graph; they do not call AWS or need configured credentials.
Live qualification must check model access, JSON replies, tool use and context
rejection for the selected model and region. This does not add Bedrock replay judges.

The default council is `DEFAULT_COUNCIL` in `triage.py`. The judge prompt
(`triage_judges.JUDGE_PROMPT`) and coordinator prompt
(`triage_coordinator.COORDINATOR_PROMPT`) are internal; operator guidance
belongs in `src/smithtune/skills/smithtune/SKILL.md`. The optional `gpt-5.6-terra` judge
alias uses OpenAI Responses with `reasoning.effort=none`; Fireworks calls set
`reasoning_effort=none`.
GLM-5.3-Flash requires reasoning, so selecting it uses `low`; the saved plan
records that exception.
Keep the request checks when changing either transport. Bump the triage agent version
when model transport or evidence presentation changes.

`sfw` (Socket Firewall) screens packages during
contributor dependency installation. It is optional: drop the `sfw` prefix if you do not
use it. It is not a smithtune runtime prerequisite. Companion CLIs and provider credentials are only needed for live
operations; the automated tests do not provision training or deployments.

CI runs `ruff check` with the rules in `pyproject.toml`; it does not enforce
`ruff format`. Run `uv run --no-sync ruff check --fix` to apply the safe autofixes.

To install your checkout as an isolated CLI:

```bash
sfw uv tool install --python 3.12 .
```

For Baseten checkpoint deployment, install the optional `baseten-deploy` extra.
It pins Truss 0.18.30 because the adapter uses its internal request builder and
raw creation response to save deployment IDs before parsing generated config.
Distribution checks exercise the released builder with mocked provider I/O.
When updating Truss, verify request shape, exact GPU allocation, error logging,
and receipt persistence. No model/GPU serving profile has been validated by
these offline tests; deployment runs text and tool-call smoke tests before
marking an endpoint ready.

`bindings.py` normalizes each trajectory UI item's `available_tools` and run/trace
metadata into the saved per-assistant tool representation. Training,
validation, and replay must consume the same tool list for each assistant target.
The Fireworks loader uses smithtune's target renderer with the official cookbook's
JSONL dataset and batching; changing only preparation masks is insufficient.
`supervision.py` owns target selection and validation; preserve its selections
across pipeline stages. See [supervision scopes](docs/datasets.md#choose-assistant-teaching-targets).
Regression coverage includes actual loader masks, tool additions/removals/schema
changes, local upload/prepare roundtrips, and capture checkpoint recovery.

## Dependency compatibility

Transformers is pinned to the patched `5.10.4`, matching the published Fireworks
cookbook. Installs require no dependency overrides. Tests verify installed package
versions, reject dependency metadata conflicts, and compare renderer outputs to
a pinned reference using a deterministic test tokenizer. The prepared-data identity
records the cookbook package version; prepare older Fireworks artifacts again
when upgrading from a Git-based installation.

Baseten uses Transformers' assistant-token masks and TRL `1.13.0` training
templates. Keep TRL pinned: its template and mask conventions are part of the
prepared-data identity. Native annotated templates pass through unchanged;
unrecognized unannotated templates fail preparation. The model support registry
remains separate from upstream template coverage.

The additional Baseten models use `native_rendering.py`: it calls the official
formatter, verifies each response against its inference prompt, and coalesces
only identical token prefixes. The training boundary requests each final assistant
target separately, with history loss masked out. Keep its implementation version in the prepared
identity when changing formatting or masks. Test model-specific stop tokens,
empty reasoning, history changes, and Unicode against the pinned real tokenizers.

Tinker uses `tml-renderers`, pinned exactly. Its formats and tokenizers ship in
the package, so its tests need no Hub access, and the prepared-data identity
records its version: upgrading it requires preparing Tinker data again. Before
upgrading, compare rendered targets and parsed completions on real trajectories
and check that each target still extends its completion prompt.

CI also downloads the exact tokenizer revisions for each supported provider/model
configuration and checks tools, reasoning, and loss masks without provisioning
training or downloading model weights. Run those checks locally with:

```bash
SMITHTUNE_TOKENIZER_TESTS=1 uv run --no-sync pytest tests/test_tokenizer_integration.py tests/baseten/test_sampling_formats.py
```

The ordinary test suite uses synthetic tokenizers and requires no Hub access.

Transformers `5.10.4` includes the fix for
[CVE-2026-9856](https://osv.dev/vulnerability/GHSA-xrqw-3rrv-vx5w). Version
`5.10.0`, the first fixed release, was withdrawn from PyPI; keep the tested,
non-yanked patch release unless compatibility checks establish a newer version.

To update the cookbook, change its version in `pyproject.toml`, inspect the upstream
diff, run `sfw uv lock`, and run the distribution checks below. Retain the renderer
reference unless a reviewed upstream behavior change requires updating it. Security
minimums for Pillow, Datasets, LangGraph, LangGraph SDK, OpenTelemetry API, and
Setuptools are declared in smithtune's dependencies and apply to fresh installs.
The build backend uses the same patched Setuptools minimum.

## Distribution checks

```bash
python scripts/check_dist.py
```

This builds smithtune's wheel and source distribution, installs dependencies from
their declared sources in clean environments, and runs tests outside the checkout.
It also tests `uv tool install` and rebuilding the wheel from the source archive.
The default wheel includes the council runner; the optional Baseten deployment
extra is tested separately. Both distributions must include the workflow skill
as package data.

CI performs these checks on Linux x86-64 and macOS ARM64 with Python 3.12. Windows
and other Python versions are not yet part of the supported test matrix. CI saves
the smithtune artifacts for inspection.

## Releases

Merge the changes and let CI pass. Set the version in `pyproject.toml`, regenerate
`uv.lock`, and publish a GitHub release
for that tested commit (for example, `v0.1.8`). The `publish.yml` workflow verifies
that the tag matches the package version, builds and tests the wheel and source
distribution, then publishes them to PyPI using Trusted Publishing.

One-time setup: create the GitHub environment `pypi`, then add a GitHub trusted
publisher to the existing `smithtune` PyPI project with owner `langchain-ai`,
repository `smithtune`, workflow `publish.yml`, and environment `pypi`. No PyPI API
token is needed. Restrict environment deployment tags to `v*` and require release
approval if desired. Publishing permissions are limited to the upload job.

Customers install the released version with:

```bash
uv tool install --python 3.12 smithtune
```

Use `uv tool upgrade smithtune` to upgrade; `smithtune --version` reads the
installed version metadata.
