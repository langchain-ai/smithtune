# Experimental SageMaker custom training

This prototype adds customer-account SageMaker Training Jobs to SmithTune. It
trains **text and tool trajectories with LoRA on one GPU or selected CPU profiles**. Qwen3.5-9B has
completed synthetic AWS runs, as have Llama 3.2 1B and Ministral 3 3B.
The Qwen3.8-27B pilot timed out waiting for GPU capacity before training. Production
training and 128K contexts still need validation. The model registry's context ceiling is not a tested GPU memory
guarantee.

Preparation reuses SmithTune's existing Baseten-compatible tokenizer, native
formatter, reasoning policy, assistant masks and conversation splits. The worker
runs Transformers + PEFT LoRA + TRL `SFTTrainer` over PyTorch inside a container
instead of calling a remote forward/backward API. Conversations are rendered on
your machine into token files that the job trains from, so the container does not
format conversations itself. It retains tool-result tokens as context without applying
loss to them. It never truncates examples or concatenates separate conversations.

## Status

Validated so far: SageMaker training, adapter export, in-job base/tuned answer
generation, collection and LangSmith evaluation on the CPU test profile and on
Qwen3.5-9B GPUs. The later synthetic 9B runs used TRL and the chunked loss:

| Longest rendered training/validation example | Instance | Peak allocated GPU memory |
| --- | --- | --- |
| 439 tokens | `ml.g5.2xlarge` (A10G, 24 GB) | 18.66 GiB |
| 1,387 tokens | `ml.g5.2xlarge` (A10G, 24 GB) | 18.92 GiB |
| 2,538 tokens | `ml.g6.2xlarge` (L4, 24 GB) | 19.90 GiB |
| 18,751 tokens | `ml.g6e.2xlarge` (L40S, 48 GB) | 34.62 GiB |

Later Qwen3.5-9B probes with accelerated kernels reached 39,469 tokens on L40S
and 94,439 on RTX PRO 6000. See the [measured memory and kernel settings](#container-and-development-checks).
These were one-epoch pipeline tests on synthetic tool conversations, not a
controlled throughput benchmark or a model-quality claim. Earlier short L40S
and A10G training runs and a separate L4 adapter reload also passed.
The CPU profile completed two epochs on 24 synthetic threads; evaluation-only
jobs also resumed saved answers. Capacity remains unpredictable despite these
successful allocations. The CPU regression also verified tool-aware saved-answer
lookup through collection, judging and LangSmith publication.

Qwen3.5-9B and Ministral 3 3B Instruct each passed a temporary endpoint
test on `ml.g7.2xlarge`. Each endpoint served one synthetic inventory prompt
with both the base model and the tuned adapter. The CLI deleted both
endpoints after inference. Use
`smithtune aws` for the [experimental endpoint lifecycle](#collect-host-and-remove-an-endpoint).
Production quality, sustained serving load, long-context training, cross-job
training resume, Spot recovery and distributed training still need validation.
Dated run notes stay outside the repo.

## Validation workers

Reloading means starting a fresh process, loading the pinned base weights plus
the exported LoRA adapter, and checking that the resulting model can generate.
The experimental `providers/sagemaker/smoke.py` worker verifies exact adapter
tensors, finite probe logits and an adapter effect, then generates base/tuned
responses to three synthetic tool prompts. It reuses the native formatter and
Baseten completion parser. There are no optimizer updates, executed tools,
paid judges, LangSmith publication or endpoint. A short-lived Training Job runs
this inference-only worker; the normal training image still runs SFT.

The smoke stages a checksummed export and its original preparation bundle.
Generation is greedy, capped at 96 new tokens per prompt. Length-limited or
malformed output is retained as a failed format check; successful model loading
does not imply correct tool behavior or an improvement over the base model.
This worker is an experimental validation utility, not a supported deployment
or replay command.

For context sizing, generate full synthetic tool histories and measure their
actual rendered lengths before paid work. Start at 4K, then 8K, with one
optimizer step over all native datums of each full conversation, using the same
BF16, rank-8 LoRA, gradient checkpointing and assistant masks. Attempt 16K only with sufficient
time and GPU-memory headroom; keep 32K and larger tests for a later stage.
Record finite loss, step time, peak allocated/reserved memory and active token
counts. These are capacity probes; task quality needs representative data.

The experimental `providers/sagemaker/benchmark.py` entrypoint implements these
bounded probes. It checksums the original preparation bundle and synthetic
cases, re-renders without truncation, and verifies measured token/target counts.
Each stage resets the rank-8 adapters, random seed and AdamW state, then runs one
optimizer group over every rendered datum of the full conversation. It uses
the training worker's chunked next-token loss, token normalization and gradient
clipping. This is a manual optimizer-group probe, not a full TRL training run;
it exports measurements rather than a trained checkpoint.
An OOM or non-finite step records the failure and skips larger cases; a skipped
16K stage is not evidence of an actual 16K failure. The first stage includes
cold CUDA/kernel overhead, so timings are initial capacity measurements rather
than steady-state throughput. There is no public benchmark CLI command yet.

Use one L40S job for the initial probes, a 600-second runtime limit, and stop on
OOM or non-finite loss. The loss now skips ignored positions and chunks the
vocabulary projection. The table above measures the full training flow up to
18,751 tokens before kernel acceleration. Longer probes are reported below.
Larger L40S instance sizes add host RAM, not GPU
memory. Benchmarking may expose a need for worker optimization or different
hardware before reaching agent-scale contexts.

With `train --evaluate`, the worker reloads the selected adapter on the same
allocation after export. This checks reload while generating replay answers
and avoids a second capacity wait. The standalone smoke worker remains useful
when testing an existing export separately.

## Prerequisites

- Python 3.12 and the optional `aws` extra on the operator's machine. In a
  checkout: `sfw uv sync --locked --extra test --extra aws --python 3.12`.
- A customer AWS identity from the standard SDK credential chain (environment,
  profile/SSO or workload role), region, and execution role in that same account.
  The role must trust `sagemaker.amazonaws.com`.
- Operator permissions for SageMaker create/describe/stop, passing that role,
  and listing/writing the chosen S3 prefix. The execution role needs input/output
  S3, ECR pull and CloudWatch access, plus applicable KMS permissions.
- For hosting: operator permissions to create/describe/delete models, endpoint
  configurations and endpoints, list their tags, and invoke endpoints. Hosting
  also checks the image with ECR `DescribeImages`. GPU quota and capacity are
  separate from training quota/capacity.
- A customer S3 bucket, a versioned ECR training image, training job quota and actual
  regional capacity. This prototype does not create IAM roles, buckets or ECR
  repositories. Studio is not required.
- Public Hugging Face access from the container to download the pinned weights
  and tokenizer. VPC settings do not make that access automatic; isolated
  training/model staging is a later extension. No operator API keys are copied
  into the job or image.

## Prepare and preview

Use the normal dataset creation/curation workflow from the [README](../README.md).
For AWS, use a separate data directory and an explicit initial context length:

```bash
smithtune prepare --provider sagemaker --model qwen3p5-9b \
  --workspace-id '<workspace-id>' --dataset-id '<dataset-id>' \
  --data-dir ./data/aws-qwen --max-seq-len 4096
```

The source dataset needs both training and validation conversations. Preparation
publishes the same LangSmith splits as the existing providers. Whole examples
over the selected context are excluded and reported, never shortened. Reusing
an existing raw export is supported with `--no-fetch`; do not relabel an old
provider's prepared manifest as SageMaker.

Create a local `aws-job.json` with real customer resource references:

```json
{
  "region": "us-west-2",
  "profile": "default",
  "role_arn": "arn:aws:iam::<account-id>:role/<execution-role>",
  "training_image": "<account-id>.dkr.ecr.us-west-2.amazonaws.com/<repository>@sha256:<image-digest>",
  "s3_prefix": "s3://<customer-bucket>/smithtune",
  "instance_type": "ml.g6e.4xlarge",
  "instance_count": 1,
  "volume_size_gb": 100,
  "max_runtime_seconds": 600
}
```

### Engine selection and the 27B pilot

The planner uses the prepared model to select a recipe. The default
`--aws-engine auto` and explicit `--aws-engine hf-peft` currently resolve to
the same single-instance worker. `--aws-trainer trl` selects its default training
loop. `--aws-trainer torch` selects the reference loop. Repeat any overrides
on both `plan` and `train`. The plan, staged bundle and export record the
resolved engine and contract version. Use an image built from this revision
for the new profile. Older images do not recognize it.

For a first 27B test, prepare a separate directory with `--model qwen3p8-27b`
and an explicit short limit such as `--max-seq-len 4096`. Use whole synthetic
tool conversations that fit and include training, validation and test rows.
Change the example config above to a high-memory instance such as
`ml.g7e.4xlarge` (96 GB GPU) and check the account's quota and rate first.
The example L40S cannot hold these weights. Preview without submitting:

```bash
smithtune plan --provider sagemaker --data-dir ./data/aws-qwen38 \
  --aws-config ./aws-job-27b.json --aws-engine auto \
  --max-epochs 1 --batch-size 1 --evaluate --max-points-per-trajectory 1
```

The 27B architecture requires at least 50.95 GiB for BF16 weights alone.
The planner checks known per-card memory limits for each configured instance
including fallbacks. Unknown families remain unverified. No instance is
selected automatically. Check the actual longest sequence, number of optimizer
steps, generated answer count, runtime and queue limits. After approval, use
the same flags on `train` and follow the collection and evaluation steps below.
Check finite losses, adapter reload, tool parsing and paired answers before
trying longer contexts. No endpoint is required.

### Smaller models on CPU or GPU

These pinned checkpoints use the same token bundle, loss, adapter
export and replay workflow. Build a fresh image including these profiles before
submitting. An older Qwen-only image cannot load them.

| Model alias | Hugging Face checkpoint | Device choices |
| --- | --- | --- |
| `lfm2p5-350m` | `LiquidAI/LFM2.5-350M` | CPU or one GPU |
| `lfm2p5-1p2b-instruct` | `LiquidAI/LFM2.5-1.2B-Instruct` | CPU or one GPU |
| `llama3p2-1b-instruct` | `unsloth/Llama-3.2-1B-Instruct` | CPU or one GPU |
| `llama3p2-3b-instruct` | `unsloth/Llama-3.2-3B-Instruct` | CPU or one GPU |
| `ministral3-3b-instruct` | `mistralai/Ministral-3-3B-Instruct-2512-BF16` | CPU or one GPU |

Llama uses Unsloth's public distributions so the worker can download pinned
weights without a Hub token. The [Llama 3.2 license](https://www.llama.com/llama3_2/license/)
applies. Ministral uses Mistral AI's BF16 checkpoint. Only the language decoder
receives LoRA adapters. The pipeline accepts text and tools only.

Use different data and run directories for each alias. To preview the smaller
model, copy the example config into `aws-cpu.json`, choose an explicit CPU type
such as `ml.m5.2xlarge`, and check the hourly rate and runtime budget.

```bash
smithtune prepare --provider sagemaker --model lfm2p5-350m \
  --workspace-id "$workspace_id" --dataset-id "$dataset_id" \
  --data-dir ./data/aws-lfm350 --max-seq-len 4096
smithtune plan --provider sagemaker --data-dir ./data/aws-lfm350 \
  --aws-config ./aws-cpu.json --max-epochs 1 --batch-size 4 \
  --evaluate --max-points-per-trajectory 1 --max-output-tokens 64
```

The instance type determines the device. CPU training uses float32 and GPU
training uses BF16. Start with short conversations and inspect actual lengths
and step counts. The context ceilings are 128,000 tokens for LiquidAI, 131,072
for Llama and 262,144 for Ministral. Size the instance for the actual data.
The 3B profiles alone need roughly 12 to 15 GiB for CPU weights before
activations, adapters or reload. Keep the default reasoning policy `omit`.

**Llama and Ministral.** Preparation saves the UTC date for reproducible
template output across runs. Each training target must follow exactly the
same tokens as its replay prompt. Llama accepts one tool call per assistant
turn with JSON keys `name` and `parameters`. Its template drops accompanying
assistant prose, so preparation excludes conversations that mix prose and
calls in one turn or contain parallel calls. Ministral accepts prose followed
by one or more `[TOOL_CALLS]name[ARGS]{...}` blocks. Check the rejection report
before submitting a job.

**LiquidAI.** These profiles use native generation masks and a plain assistant
prompt. Replay parses
bracketed tool calls with identifier names and literal keyword arguments.
The native template puts any assistant prose before the call list. Extra
text after the call list fails the format check. Preparation rejects targets
whose tool names or arguments cannot be recovered from the rendered tokens.
Malformed completions stay visible as failed format checks. Generated calls
are never executed.

Both LiquidAI profiles and Llama 3.2 1B completed a local CPU check with their pinned weights on 24
synthetic inventory conversations. One epoch trained 45 targets across 18
training conversations with five optimizer updates. The worker verified each
export, reloaded the adapter and generated paired responses on two held-out
tool prompts. All three adapters reproduced both tool names and arguments.
The Llama base used `function` in place of `name`, and the LiquidAI 1.2B base
appended prose after the calls. Both failed their native format checks.
Llama 3.2 3B passed preparation with its pinned tokenizer and worker tests
with a reduced, randomly initialized model. Its full weights remain untested.

**SageMaker GPU checks.** The following profiles trained on the same 24
synthetic conversations for one epoch with five optimizer updates. Each job
exported its adapter, reloaded it and generated ten answers across five
held-out actions from two conversations. The CLI verified both exports.

| Model | Instance | Peak allocated GPU memory | Validation loss (base → tuned) |
| --- | --- | ---: | ---: |
| Llama 3.2 1B Instruct | `ml.g6e.4xlarge` | 2.87 GiB | 0.851 → 0.347 |
| Ministral 3 3B Instruct | `ml.g6.4xlarge` | 7.71 GiB | 0.341 → 0.019 |

Both tuned variants matched the expected tool and arguments on both calls.
Ministral reproduced all three text references. Llama reported both counts
correctly but answered one stock sufficiency question incorrectly. These
small checks establish pipeline behavior. They do not establish general
quality or memory requirements at longer contexts. Both adapters passed
local HTTP checks and offline deployment planning. On a live SageMaker
endpoint, both the base and tuned Ministral variants returned the expected
tool name and arguments. After cleanup, separate AWS lookups confirmed that
the endpoint, endpoint configuration and hosting model were gone. Llama 3.2
1B still needs a hosted endpoint test.

### Pipeline tests on CPU instances

The `qwen3p5-0p8b-test` profile uses the pinned Qwen3.5-9B tokenizer, chat
template and renderer with the much smaller `Qwen/Qwen3.5-0.8B` weights, so the
whole job lifecycle (staging, submission, training, export, collection) can be
exercised on a CPU instance for cents. Prepare with
`--model qwen3p5-0p8b-test` and set `instance_type` to an `ml.m*`, `ml.c*` or
`ml.r*` type (for example `ml.m5.2xlarge`); the planner then runs the worker on
`cpu`. CPU types also work with the smaller profiles above. Qwen 9B
and 27B require a GPU. Keep instance preferences all-CPU or all-GPU.
`ml.t*` burstable types are not accepted.

The instance above passed the short synthetic smoke; it is **not a long-context
hardware recommendation**. Choose hardware and a runtime budget before paid
execution. The worker uses GPU 0 only, even if the selected instance has more
GPUs. Extra instances are rejected.
Optional fields: `hourly_rate_usd` (per-instance rate for an estimate), `subnets`
and `security_group_ids` together, `output_kms_key` (also used for input uploads),
and `volume_kms_key`. Never put credentials in this file.

```bash
smithtune plan --provider sagemaker --data-dir ./data/aws-qwen \
  --aws-config ./aws-job.json --max-epochs 1 --batch-size 2
```

Planning makes no AWS calls and provisions nothing. It returns the exact
`CreateTrainingJob` request, dataset checksums, worker settings and limitations.
The optional cost estimate uses the supplied rate and runtime; it is not an
invoice or spending cap. Provisioning, storage, logs and any later serving can
add cost. Quota approval is separate from available GPU capacity.

### Token files and single-pass training

The first `plan` for a data directory renders its training and validation
conversations into `<data-dir>/tokens/` and later plans reuse them. The cache is
bound to the prepared files' hashes, so preparing again renders again. Rendering
a large dataset takes minutes, and the files are large when nothing merges: about
615 MB for 104 OpenSWE conversations up to 131K tokens with the Qwen3.5 formatter.
`train` copies the token files into the job's input with checksums.

Each line of `tokens/train.jsonl` and `tokens/validation.jsonl` is one sequence:
its token IDs, the `[start, end)` spans that carry loss, and where each
per-target example ended. SmithTune renders one example per assistant target,
each repeating the earlier conversation with loss on that answer only. When one
example is an exact token prefix of the next and the next puts no loss on those
tokens, they are merged into one sequence that carries every target's loss. A
causal model scores each position from the tokens before it, so the token-level
losses are the same and the history is processed once. Examples that do not
nest, for instance after a change of tools, stay separate.

How much this saves depends on the formatter. Measured on the OpenSWE dataset,
per-target examples repeat history 19 times over with the GLM-5.3-Flash formatter
(129.5M tokens per epoch against 6.7M) and 23 times with DeepSeek-V4, and both
nest exactly. Qwen3.5 does not nest: its formatter keeps one boundary token
separate in the answer being trained and merged in later history. Qwen3.8 examples can merge when the exact prefix check passes.
Review the resulting step count when changing profiles.

`plan` reports `training_examples`: conversations, sequences, targets, tokens and
the repeated per-target token total for each split, plus optimizer steps per
epoch. `--batch-size` counts sequences per optimizer step, so a merged dataset
has far fewer steps per epoch at the same value; `plan` warns when there are
fewer than ten. `--aws-rendering per-target` on **both** `plan` and `train`
expands merged sequences back to one example per target from the same files.
Fireworks and Baseten are unaffected and still receive one example per target.

### Try alternative instance sizes when capacity is unavailable

AWS supports an ordered `InstancePreferences` list inside **one training job**.
If the preferred type lacks capacity, SageMaker can select another listed type.
SmithTune does not submit parallel jobs or retry with new job names. This is
capacity selection before training; it does not recover an out-of-memory error,
a failed training loop, or a Spot interruption.

In `aws-job.json`, replace `instance_type` and the optional `hourly_rate_usd`
with the following fields. Keep the role, image, S3 prefix, region, instance count
and runtime settings from the earlier example:

```json
{
  "instance_preferences": [
    {"instance_type": "ml.g6e.2xlarge", "hourly_rate_usd": 2.80},
    {"instance_type": "ml.g6e.4xlarge", "hourly_rate_usd": 3.76}
  ],
  "max_pending_seconds": 1800
}
```

These are observed `us-west-2` on-demand training rates on 2026-10-15, not
automatically fetched prices. Verify the rates for your account/region before
running. Both example types have one L40S GPU; the second has more host RAM.
The 4xlarge completed the earlier short smoke; the 2xlarge later completed the
18,751-token synthetic profile in the status table. Neither is a qualified
32K/128K or production hardware profile.

Supply 1–5 unique GPU types in preferred order, each with a positive hourly rate.
The plan shows every option and uses the **highest listed rate** for its headline
runtime estimate (about $0.63 for ten minutes with these choices). Billing uses
the actual selected instance. The worker still uses only one GPU and one
instance, so select hardware that can independently hold the workload. Quotas,
permissions and compatible hardware are still required for the alternatives.
Concurrent jobs with overlapping preferences can hit a per-type quota even
while the first job is pending. Check the saved receipt and AWS job status
before retrying. Once you confirm the submission failed, use a fresh run
directory and ID with disjoint instance choices or wait for the first job to finish.

`max_pending_seconds` is required for preferences and optional for a fixed type.
AWS's minimum is **1,800 seconds / 30 minutes** and its maximum 28 days
(2,419,200 seconds). It limits total capacity waiting across the list, separately
from `max_runtime_seconds`. Use `aws stop --confirm` for an earlier manual cutoff.
The CLI reports the selected type/count/rate once AWS returns the selection;
this does not mean training has started. No Spot integration is exposed.

### Reserved capacity, warm pools and remote debug

Three optional fields in `aws-job.json` support longer jobs on reserved GPUs.
None is sent to AWS unless set.

```json
{
  "instance_type": "ml.p6-b300.48xlarge",
  "training_plan_arn": "arn:aws:sagemaker:us-west-2:<account-id>:training-plan/<plan-name>",
  "keep_alive_seconds": 1800,
  "enable_remote_debug": true,
  "max_runtime_seconds": 80000
}
```

- `training_plan_arn` runs the job on a SageMaker training plan you have already
  bought. SmithTune does not search for or buy plans. It needs one fixed `ml.p*`
  instance type, the one the plan reserved, in the same region and account, and
  cannot be combined with `instance_preferences`. `plan` then shows compute as
  prepaid instead of an hourly estimate. SageMaker starts terminating instances
  30 minutes before the plan's window ends. The worker reads the window's expiry
  inside the job and stops starting epochs it could not finish before then, so
  the best completed epoch is still exported. The first epoch always starts.
- `keep_alive_seconds` (1 to 3,600) keeps the instance in a warm pool after the
  job ends, so the next job with the same settings starts on it without a new
  capacity wait. It needs a warm-pool quota for the instance type; with a quota
  of zero AWS keeps nothing. **A warm pool is billed until it is released or
  expires.** Stopping a job does not release it. `aws status` reports
  `warm_pool`, and `aws stop --confirm` releases it once the job has ended and
  the pool is available.
- `enable_remote_debug` lets you open a shell in the running container through
  AWS Systems Manager: `aws ssm start-session --target
  sagemaker-training-job:<job-name>_algo-1`. The execution role needs the
  `ssmmessages` channel permissions and your identity needs `ssm:StartSession`.
  Whether it works on training-plan jobs has not been tested here.

`max_runtime_seconds` may be up to 432,000 (five days, the default account
quota). Instance types with a family suffix, such as `ml.p6-b300.48xlarge`, are
accepted. The worker still uses one instance and one GPU; these settings do not
add multi-GPU training.

## Submit only after approval

Repeat shared settings from the plan. Submission requires an explicit
`--confirm`, creates paid compute, and returns as soon as AWS accepts the job:

```bash
smithtune train --provider sagemaker --data-dir ./data/aws-qwen \
  --run-dir ./runs/aws-qwen-001 --run-id aws-qwen-001 \
  --aws-config ./aws-job.json --max-epochs 1 --batch-size 2 --confirm

smithtune aws status --run-dir ./runs/aws-qwen-001
smithtune aws wait --run-dir ./runs/aws-qwen-001 \
  --timeout 600 --stop-if-queued --confirm
```

`wait` only stops at its deadline when AWS still reports `Pending` and no training
start. It never submits a replacement or changes hardware. If compute has started,
the job continues under its original AWS runtime limit. Check the returned status;
`Stopping` still requires polling. To explicitly stop any nonterminal job:

```bash
smithtune aws stop --run-dir ./runs/aws-qwen-001 --confirm
```

**Closing the terminal does not stop the job.** AWS enforces the configured
maximum runtime and releases training compute after termination. `stop` requests
termination; poll `status` until terminal. A submission timeout may mean the job
was created: inspect its saved receipt with `status` before retrying. Never
submit a second name just to recover a lost response.

Local files include `plan.json`, `request.json`, a frozen `input/` bundle and
`job.json`. An existing job name or nonempty S3 run prefix is rejected before
upload. S3 input/checkpoint/output objects remain until the customer removes
them; job termination does not delete them.

## Worker and output contract

The cloud-neutral code is in `training/`; the SageMaker entrypoint only resolves
AWS's input/output paths. The [architecture guide](open-training.md) explains what
can be reused by Vertex. `training/contracts.py` describes training intent and
validates the bundle against the implemented recipe; AWS compute settings stay
separate. No Vertex scaffold is included in this branch. The default backend is TRL's `SFTTrainer`,
configured to consume pre-rendered IDs and labels without packing, truncation or
chat-template rewriting; `--aws-trainer torch` on **both** `plan` and `train`
selects the reference loop used by the parity tests. Both backends use TRL's
chunked next-token loss: positions without a training target never reach
`lm_head`, and scored positions are projected in 256-token checkpointed chunks,
so full-vocabulary logits are never materialized. Small CPU tests establish
loss, gradient and update parity with the full-logits objective. The table
above reports GPU memory with the chunked loss; its savings against the
original full-logits implementation have not been measured. Equivalence with
Fireworks/Baseten's private optimizers has not been measured.

`--aws-lora-targets` chooses the adapted modules inside the language model's
decoder layers: `attention` (q/k/v/o, the default) or `all-linear` (adds the
MLP on every model, plus linear-attention projections on Qwen or
short-convolution projections on LFM2). The vision encoder, embeddings and
`lm_head` are never adapted. Changing targets changes memory and what is
learned, so repeat measurements after changing them.

The job input is a version-2 bundle: the prepared files, the token files and,
with `--evaluate`, the replay cases and their prompt token IDs, all checksummed
in `bundle.json`. The bundle names the training engine it was staged for
(`hf-peft`, this worker) and a worker refuses a bundle for another engine. The
models, LoRA target sets and limits an engine supports are listed in one profile
in `training/engines.py`; a different trainer with its own image would add its
own profile and read the same bundle.

The worker validates the checksums and trains from the token files. Each
microbatch is one sequence; gradients are accumulated to `--batch-size`,
normalized over active assistant tokens in that optimizer group, including its
final partial batch. HF performs the causal label shift once. This specifies our
objective; it does not claim numerical equivalence with providers' private
optimizer implementations. Bundles from earlier versions carry no token files
and are still rendered inside the job.

The default LoRA recipe targets the language model's full-attention
`q_proj/k_proj/v_proj/o_proj` modules, with alpha `2 × rank`, no adapter dropout,
AdamW, constant learning rate, zero weight decay and gradient clipping at 1.0.
The lowest validation loss chooses the best checkpoint; patience and minimum
delta independently determine when to stop.

SageMaker uploads `/opt/ml/model` as a model artifact archive:

- `adapter/`: selected PEFT adapter, **not merged standalone model weights**.
- `tokenizer/` and `base_config/`: matching tokenizer/config assets.
- `result.json`: model revision, dataset hashes, settings, loss history, selected
  epoch, sequence measurements and peak GPU memory. Version 2 also records the
  engine, training tokens per second for each epoch, the validation loss with
  the adapter disabled next to the selected adapter's (`heldout`), a `parity`
  status, and `stopped_early` when the time budget ended training.
- `artifact.json`: versioned per-file SHA-256 manifest used during collection and
  serving. Earlier exports are upgraded locally only after their original training
  provenance is verified.

Completed epochs in `/opt/ml/checkpoints` contain adapters, optimizer/RNG state
and a final `complete.json` marker. SageMaker synchronizes that directory to S3.
Only marked epochs are coherent; mid-epoch progress can be lost. Loading these
checkpoints into a new job is not yet implemented.

`aws status` returns the model artifact S3 URI and CloudWatch log location.
Training creates **no endpoint**. Use the explicit steps below for hosting.

## Evaluate without an endpoint

`train --evaluate` bundles the held-out replay cases with the job. After the
best adapter is exported, the same instance reloads the base weights plus that
adapter and generates every case's answer twice, base first (adapter disabled)
and then tuned, one model in memory at a time. Each answer is appended to
`evaluation/predictions.jsonl` under the checkpoint directory, which SageMaker
synchronizes to S3 while the job runs, so a stop keeps every answer written so
far. Generation ends before the job's runtime limit; whatever is finished is
kept. Judging and LangSmith publication never run in the job.

```bash
smithtune train --provider sagemaker --data-dir ./data/aws-qwen \
  --run-dir ./runs/aws-qwen-002 --run-id aws-qwen-002 \
  --aws-config ./aws-job.json --max-epochs 1 --batch-size 2 \
  --evaluate --max-points-per-trajectory 1 --max-output-tokens 128 --confirm
smithtune aws wait --run-dir ./runs/aws-qwen-002 --timeout 3600
smithtune aws collect --run-dir ./runs/aws-qwen-002
smithtune evaluate --provider sagemaker --data-dir ./data/aws-qwen \
  --run-dir ./runs/aws-qwen-002 --confirm
```

Submission renders each replay prompt on your machine and bundles the prompt
token IDs and stop tokens, so the job generates without a formatter and saves
the output token IDs. `evaluate` parses them locally with the same parser the
other providers use. Runs made before this change saved parsed answers and are
read as before.

`evaluate` refuses to publish when the tuned adapter's held-out loss is exactly
the base model's, or when `parity` is `failed`: an adapter that was not applied
would otherwise be compared with itself. This worker trains and generates
through one forward path, so its parity is `same_engine`.

`plan` shows the case count, the output budget, the worst-case generated
tokens and the judge calls that `evaluate` will make. `--aws-max-cases`
(default 50) is a guard, not a selector: lower `--max-points-per-trajectory`
when the test split produces more cases. Keep the output budget small on CPU
pipeline runs.

Training and evaluation succeed separately. `collect` and `aws status` report
`training` and `evaluation` outcomes; the job completes even when evaluation
fails or stops early, and `evaluate` refuses to publish while answers are
missing. To finish an incomplete evaluation, submit an evaluation-only job.
It requires the replay cases bundled by `train --evaluate` and reuses the
run's checkpoint prefix, so already-saved answers resume:

```bash
smithtune aws evaluate-job --run-dir ./runs/aws-qwen-002 --confirm
smithtune aws wait --run-dir ./runs/aws-qwen-002/evaluation-jobs/<job-name> --timeout 3600
smithtune aws collect --run-dir ./runs/aws-qwen-002
```

`evaluate` reuses the generation settings saved in the job; omit or match
`--max-output-tokens` and `--max-points-per-trajectory`. It compares the
adapter with its own base model, needs only the judge's credentials, and
publishes the same LangSmith comparison as the other providers.

Saved answers are bound to the exact messages, tool schemas and output budget.
Resume rejects changed requests rather than reusing stale answers. Older
exports remain readable through their original saved cases; an evaluation-only
job also checks the case-file hash against the verified export before reusing
legacy answers. It never rewrites those records. Older local replay directories
must use a new `--output-dir` after the tool-aware lookup change; this reuses
the exported model answers without generating them again, but judging and
publication in the new directory can incur their normal costs.

## Collect, host and remove an endpoint

Once training is `Completed`, download and verify the adapter export:

```bash
smithtune aws collect --run-dir ./runs/aws-qwen-001
```

Collection checks the original job's S3 output prefix, bounds archive size,
rejects links/traversal, and validates model identity and saved training inputs.
It writes `artifact/` and `collection.json` under the run directory. Rerunning
collection verifies the local copy rather than replacing it.

Create `aws-endpoint.json` with a real image digest and **current hosting rate**:

```json
{
  "serving_image": "<account-id>.dkr.ecr.us-west-2.amazonaws.com/<repository>@sha256:<new-image-digest>",
  "instance_type": "ml.g6.4xlarge",
  "hourly_rate_usd": 1.654,
  "max_context_tokens": 4096,
  "max_new_tokens": 96,
  "startup_timeout_seconds": 600,
  "inference_ami_version": "al2023-ami-sagemaker-inference-gpu-4-1",
  "provision_timeout_seconds": 300
}
```

The rate is illustrative. Check current pricing before deployment. L4 passed
a short reload job. Both G7 endpoint tests used short prompts. Serving real
4K workloads remains unvalidated. Use an image that supports SageMaker's
`train` and `serve` entrypoints and includes the selected model profile.
Hosting loads the pinned base model plus the exported adapter. The image currently
needs outbound Hugging Face access, even with VPC settings. This is not yet a fully
isolated deployment. No model weights are embedded in the image.

`inference_ami_version` is optional and selects the host GPU driver/runtime.
The current Linux image uses PyTorch's CUDA 13 wheel; AWS documents NVIDIA driver
580 and CUDA 13 for `al2023-ami-sagemaker-inference-gpu-4-1`. Older inference AMIs
list CUDA 12 drivers. Local CPU image tests do not establish host-driver compatibility.
`provision_timeout_seconds` optionally sets AWS's capacity-provisioning timeout
(300–3,600 seconds), separately from model-download and container-health timeouts.
It is not a total deployment deadline or spending cap, and deletion may still need
to wait for an in-progress operation. Endpoint status retains AWS's `failure_reason`
when available, even if no log group was created. See AWS's
[ProductionVariant reference](https://docs.aws.amazon.com/sagemaker/latest/APIReference/API_ProductionVariant.html).

For capacity fallback within the same region, replace `instance_type` and
`hourly_rate_usd` with an explicit ordered `instance_preferences` list:

```json
{
  "instance_preferences": [
    {"instance_type": "ml.g6.4xlarge", "hourly_rate_usd": 1.654},
    {"instance_type": "ml.g5.4xlarge", "hourly_rate_usd": 2.03}
  ],
  "provision_timeout_seconds": 300
}
```

Keep the other serving-image/context fields from the complete config above.
This maps to AWS's native `InstancePools`, with priorities in list order and
**one total instance**, not one per pool. Supply 1–5 unique GPU options and their
current hosting rates. Each option must fit the same model and workload; this
does not automatically size GPUs or guarantee capacity. The provisioning timeout
covers all pools together. The plan estimates the highest approved hourly rate;
AWS charges for the instance actually provisioned. Status records the count for
each pool when AWS reports it. See [AWS instance pools](https://docs.aws.amazon.com/sagemaker/latest/dg/realtime-endpoints-heterogeneous.html).

```bash
smithtune aws deploy-plan --run-dir ./runs/aws-qwen-001 \
  --endpoint-config ./aws-endpoint.json --endpoint-name aws-qwen-pilot-001

# Creates a dedicated, continuously billed GPU endpoint after approval.
smithtune aws deploy --run-dir ./runs/aws-qwen-001 \
  --endpoint-config ./aws-endpoint.json --endpoint-name aws-qwen-pilot-001 --confirm

smithtune aws endpoint-status --run-dir ./runs/aws-qwen-001 --timeout 600
```

The offline plan includes the exact CreateModel, CreateEndpointConfig and
CreateEndpoint requests, supplied hourly rate and cleanup command. Deployment
saves an ownership receipt **before** creating resources. After a timeout, use
`endpoint-status` or repeat the identical `deploy` command; it reconciles the
recorded names and ownership. It refuses to guess when a prior creation is still
ambiguous. Without an explicit preference list it requests only the selected
instance type; with a list AWS may use only those approved options. It never
starts another endpoint as a retry.

Use an input JSON file such as:

```json
{
  "messages": [{"role": "user", "content": "Say hello in one sentence."}],
  "tools": [],
  "max_new_tokens": 32,
  "variant": "tuned"
}
```

```bash
smithtune aws invoke --run-dir ./runs/aws-qwen-001 --input ./request.json --confirm
smithtune aws undeploy --run-dir ./runs/aws-qwen-001 --timeout 600 --confirm
```

The pilot endpoint supports one greedy generation at a time, messages/tools in
the native format, and `base`/`tuned` variants on the same loaded model. It preserves
the tool parser and rejects prompt-plus-output lengths above the configured limit.
It does not execute tools, stream, batch, autoscale or provide an OpenAI-compatible
API. The synchronous SageMaker request has a service response deadline; test actual
latency before raising generation/context limits. InService is a health signal,
not a quality or throughput result.

**Billing continues until AWS deletes the endpoint.** Status timeouts and closing
the CLI do not stop billing. Deletion checks receipt ownership, removes the endpoint
first, and then its configuration/model after the endpoint disappears. If the
result is `Deleting`, `CleanupPending`, `CleanupUncertain` or an error, run the cleanup command again
and inspect status. Unknown creation outcomes are never reported as proven cleanup.
AWS can reject deletion while an endpoint is still `Creating` with
`Cannot update in-progress endpoint`. The cleanup loop preserves its dependencies
and retries that response until its wait deadline. A readiness timeout therefore
cannot guarantee immediate cancellation or a fixed hosting cost.
Artifacts and checkpoints in S3 remain. After `Deleted`, a new endpoint name can
be deployed from the same artifact; prior receipts move to `endpoint/history/`.

For an **authorized** live test, use a temporary endpoint:

```bash
smithtune aws endpoint-smoke --run-dir ./runs/aws-qwen-001 \
  --endpoint-config ./aws-endpoint.json --endpoint-name aws-qwen-smoke-001 \
  --input ./request.json --timeout 600 --confirm
```

It creates a fresh endpoint, saves base/tuned generations and requests cleanup in
a `finally` block, including on invocation/readiness failure. It cannot borrow an
active endpoint. Results and cleanup state are saved under `endpoint/`.
`all_formats_valid` reports the parser checks;
`Completed` alone means the lifecycle finished, not that the model improved. The timeout
bounds each readiness/cleanup wait, **not total AWS spend**; process termination or
API failure can leave cleanup pending. No AWS-side expiry is configured. The whole
lifecycle is tested with mocked AWS APIs and tiny real CPU models.

## Container and development checks

The [Dockerfile](../docker/sagemaker/Dockerfile) uses the repository's lockfile and
the optional `aws-training` dependencies. Its build context excludes datasets,
run artifacts and secrets. The Python 3.12 Debian bookworm base is pinned by
digest; update that pin deliberately and build for Linux x86-64:

```bash
docker build --platform linux/amd64 --provenance=false \
  --output type=image,name=smithtune-sagemaker:dev,oci-mediatypes=false \
  -f docker/sagemaker/Dockerfile .
```

Use **Docker V2 schema 2** for an image that will serve an endpoint. A live
CreateModel call rejected an OCI image manifest even though Training Jobs had
accepted that format. The explicit exporter settings above avoid that mismatch.
After pushing, verify ECR's `imageManifestMediaType` is
`application/vnd.docker.distribution.manifest.v2+json` and use the published digest.

The locked PyTorch wheel supplies CUDA user-space libraries; the L40S
SageMaker host passed the GPU smoke. The `aws-training` extra pins
`flash-linear-attention`, whose Triton kernels replace the PyTorch fallback for
Qwen3.5's linear-attention layers on CUDA; the image installs `gcc` and libc
headers because Triton builds its launchers at runtime. `causal-conv1d` is not
bundled (source-only, needs the CUDA compiler); its layer uses PyTorch's
convolution. The worker's `runtime` log event reports which kernels loaded, and
each epoch record includes `train_seconds` and `validation_seconds`. The
Dockerfile still sets `TORCH_DISABLE_NATIVE_JIT=1` so PyTorch 2.14's eager Triton
overrides stay off; an early run without a compiler failed in that path.

Measured on 2026-11-06 with the same data and settings as the earlier PyTorch-path runs
(one epoch, attention LoRA rank 8, TRL chunked loss, gradient checkpointing):

| Longest example | GPU | Training time (before → after) | Peak memory (before → after) |
|---|---|---|---|
| 4,848 tokens | RTX PRO 4500 (32 GB) | 265 s → 170 s | 22.05 → 20.08 GiB |
| 18,751 tokens | L40S (48 GB) | 650 s → 174 s | 34.62 → 27.04 GiB |

Losses matched step for step within bf16 noise. The first optimizer step of each job
includes roughly 80 seconds of Triton compilation; later steps were about 3× faster
at 4.8K tokens and about 10× faster at 18.8K. Two longer synthetic probes on
the same image then measured 37.46 GiB at 39,469 tokens (L40S) and 65.23 GiB at
94,439 tokens (`ml.g7e.2xlarge`, RTX PRO 6000 Blackwell, 96 GB). All four points fit
17.60 GiB + 0.504 GiB per 1K tokens within 0.05 GiB (previously 0.91 GiB per 1K
without the kernels). At that rate the 131,072-token limit needs about 84 GiB, but
that estimate still needs a live run on a 96 GB card. In `us-west-2`, `ml.p5.4xlarge` (one H100) training
requires a flexible training plan; on-demand submission is rejected.
Inspect the image before pushing to the customer's approved ECR repository,
then use its immutable digest
in the job config. No image is automatically built or pushed by SmithTune.

```bash
sfw uv sync --locked --extra test --extra aws --extra aws-training --python 3.12
uv run --no-sync pytest tests/test_sagemaker*.py tests/test_open_training_*.py tests/test_hf_sft.py tests/test_token_sequences.py
```

Start with synthetic data and a short context for the first approved AWS smoke
test. Then test the real required context length and representative trajectories
before expanding the CLI, model lineup or serving integration.
