"""SageMaker filesystem adapter for the shared training/serving image."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import signal
import time

from smithtune.artifacts import _json_dump
from smithtune.training import hf_sft as worker


# Leave generation time for the final upload before SageMaker enforces its limit.
EVALUATION_MARGIN_SECONDS = 180
# SageMaker starts terminating instances this long before a training plan's reserved window ends.
BLOCK_TERMINATION_LEAD_SECONDS = 1800


def generation_deadline(started: float, environment=os.environ, *, wall_clock=time.time) -> float | None:
    """When to stop starting work, so exports and saved answers upload.

    The earlier of the job's runtime limit and, on reserved capacity, the moment
    SageMaker begins terminating instances. AWS documents the expiry variable as
    milliseconds since the Unix epoch; anything else is ignored.
    """
    deadlines = []
    try:
        deadlines.append(started + max(60, int(environment["SMITHTUNE_MAX_RUNTIME_SECONDS"]) - EVALUATION_MARGIN_SECONDS))
    except (KeyError, ValueError):
        pass
    try:
        remaining = int(environment["SAGEMAKER_CURRENT_CAPACITY_BLOCK_EXPIRATION_TIMESTAMP"]) / 1000 - wall_clock()
    except (KeyError, ValueError):
        remaining = 0
    if remaining > 0:
        deadlines.append(started + max(60, remaining - BLOCK_TERMINATION_LEAD_SECONDS - EVALUATION_MARGIN_SECONDS))
    return min(deadlines) if deadlines else None


def main(argv=None):
    started = time.monotonic()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", nargs="?", choices=["train", "evaluate", "serve"], default="train")
    parser.add_argument("--input-dir", type=Path, default=Path(os.environ.get("SM_CHANNEL_TRAINING", "/opt/ml/input/data/training")))
    parser.add_argument("--model-dir", type=Path, default=Path(os.environ.get("SM_MODEL_DIR", "/opt/ml/model")))
    parser.add_argument("--checkpoint-dir", type=Path, default=Path("/opt/ml/checkpoints"))
    args = parser.parse_args(argv)
    if args.command == "train" and os.environ.get("SMITHTUNE_WORKER_COMMAND") == "evaluate":
        args.command = "evaluate"
    try:
        if args.command == "serve":
            from smithtune.training.serving import serve
            serve(args.model_dir)
            return
        from smithtune.training.evaluation import request_stop
        # A stop request (smithtune aws stop, or the runtime limit) finishes the
        # current answer and records the evaluation as incomplete.
        signal.signal(signal.SIGTERM, request_stop)
        deadline = generation_deadline(started)
        if args.command == "evaluate":
            worker.run_evaluation_only(args.input_dir, args.model_dir, args.checkpoint_dir, deadline=deadline)
        else:
            worker.run(args.input_dir, args.model_dir, args.checkpoint_dir, deadline=deadline)
    except Exception as exc:
        diagnostic = worker.failure_diagnostics(exc)
        print(json.dumps(diagnostic), flush=True)
        output = Path(os.environ.get("SM_OUTPUT_DATA_DIR", "/opt/ml/output/data"))
        output.mkdir(parents=True, exist_ok=True)
        _json_dump(output / "worker-failure.json", diagnostic)
        (output.parent / "failure").write_text(f"Worker failed at {diagnostic['stage']} ({diagnostic['error_kind']}); inspect worker diagnostics.\n")
        raise SystemExit(1) from None


if __name__ == "__main__":
    main()
