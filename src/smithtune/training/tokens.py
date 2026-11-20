"""Token files: what a training engine reads instead of conversations.

Conversations are rendered once, where SmithTune's pinned tokenizer and
formatter are installed. An engine then needs only these files: each JSONL line
is one sequence with its token IDs, the half-open spans that carry loss, and
where each merged per-target datum ended. Labels are unshifted, as elsewhere.
"""
from __future__ import annotations

from dataclasses import asdict
from pathlib import Path

from smithtune.artifacts import _json_dump, _jsonl_dump, _load_json, _load_jsonl
from smithtune.providers.base import ModelSpec, PipelineError
from smithtune.rendering import TokenSequence, coalesce_nested_datums, render_row_tokens

TOKEN_SCHEMA_VERSION = 1
TOKEN_SPLITS = ("train", "validation")
TOKEN_FILES = ("tokens/manifest.json", "tokens/train.jsonl", "tokens/validation.jsonl")


def _spans(weights: list[float]) -> list[list[int]]:
    spans, start = [], None
    for index, weight in enumerate([*weights, 0.0]):
        if weight and start is None:
            start = index
        elif not weight and start is not None:
            spans.append([start, index])
            start = None
    return spans


def write_token_files(rows: dict[str, list[dict]], model: ModelSpec, renderer, directory: Path, *,
                      prepared_sha256: dict[str, str]) -> dict:
    """Render training and validation rows, merge nested targets and write the token files.

    Every per-target datum passes the trainer's own checks before merging, so a
    merged file can never accept a target the separate datums would reject.
    """
    from smithtune.training.contracts import sha256_file
    from smithtune.training.hf_sft import to_trainer_example

    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    summary: dict[str, dict[str, int]] = {}
    for split in TOKEN_SPLITS:
        stats = dict.fromkeys(("conversations", "sequences", "targets", "tokens", "per_target_tokens",
                               "supervised_tokens", "max_sequence_tokens"), 0)

        def records(split=split, stats=stats):
            for conversation, row in enumerate(rows[split]):
                example_id = row.get("_source", {}).get("example_id", "unknown")
                try:
                    datums = render_row_tokens(row, model, renderer=renderer, include_loss_mask=True, reduction="none")
                    if not datums:
                        raise PipelineError("renderer produced no datums")
                    scored = sum(sum(label != -100 for label in to_trainer_example(
                        datum, max_seq_len=model.training_context_limit)["labels"]) for datum in datums)
                except PipelineError as exc:
                    raise PipelineError(f"example {example_id}: {exc}") from exc
                sequences = coalesce_nested_datums(datums)
                if sum(int(sum(sequence.token_weights)) for sequence in sequences) != scored:
                    raise PipelineError(f"example {example_id}: merging changed the number of scored tokens")
                stats["conversations"] += 1
                stats["targets"] += len(datums)
                stats["per_target_tokens"] += sum(len(datum.token_ids) for datum in datums)
                stats["supervised_tokens"] += scored
                for sequence in sequences:
                    stats["sequences"] += 1
                    stats["tokens"] += len(sequence.token_ids)
                    stats["max_sequence_tokens"] = max(stats["max_sequence_tokens"], len(sequence.token_ids))
                    yield {"conversation": conversation, "example_id": example_id, "input_ids": sequence.token_ids,
                           "spans": _spans(sequence.token_weights), "datum_ends": sequence.datum_ends}

        _jsonl_dump(directory / f"{split}.jsonl", records())
        if not stats["sequences"]:
            raise PipelineError(f"no {split} sequences were rendered")
        summary[split] = stats
    manifest = {
        "schema_version": TOKEN_SCHEMA_VERSION, "model": asdict(model), "prepared_sha256": dict(prepared_sha256),
        "splits": summary,
        "files": {f"{split}.jsonl": sha256_file(directory / f"{split}.jsonl") for split in TOKEN_SPLITS},
    }
    _json_dump(directory / "manifest.json", manifest)
    return manifest


def read_token_manifest(directory: Path) -> dict:
    manifest = _load_json(Path(directory) / "manifest.json")
    if (not isinstance(manifest, dict) or manifest.get("schema_version") != TOKEN_SCHEMA_VERSION
            or not isinstance(manifest.get("splits"), dict) or set(manifest["splits"]) != set(TOKEN_SPLITS)
            or not isinstance(manifest.get("files"), dict)
            or set(manifest["files"]) != {f"{split}.jsonl" for split in TOKEN_SPLITS}):
        raise PipelineError("unsupported token manifest")
    return manifest


def read_token_split(directory: Path, split: str, *, max_seq_len: int) -> list[list[TokenSequence]]:
    """Return a split's conversations, each a list of sequences, exactly as written."""
    if split not in TOKEN_SPLITS:
        raise PipelineError("token files exist for the train and validation splits only")
    conversations: list[list[TokenSequence]] = []
    for record in _load_jsonl(Path(directory) / f"{split}.jsonl"):
        tokens, spans, ends = (record.get(name) if isinstance(record, dict) else None
                               for name in ("input_ids", "spans", "datum_ends"))
        position = record.get("conversation") if isinstance(record, dict) else None
        if (not isinstance(tokens, list) or not tokens or len(tokens) > max_seq_len
                or any(type(token) is not int or token < 0 for token in tokens)
                or not isinstance(spans, list) or not spans or not isinstance(ends, list) or not ends
                or any(type(end) is not int for end in ends) or ends != sorted(set(ends))
                or ends[0] < 1 or ends[-1] != len(tokens)
                or type(position) is not int or position < 0
                or position not in (len(conversations) - 1, len(conversations))):
            raise PipelineError(f"invalid {split} token record")
        weights, previous = [0.0] * len(tokens), 0
        for span in spans:
            if (not isinstance(span, list) or len(span) != 2 or any(type(edge) is not int for edge in span)
                    or not previous <= span[0] < span[1] <= len(tokens)):
                raise PipelineError(f"invalid {split} loss span")
            weights[span[0]:span[1]] = [1.0] * (span[1] - span[0])
            previous = span[1]
        if position == len(conversations):
            conversations.append([])
        conversations[-1].append(TokenSequence(tokens, weights, ends))
    if not conversations:
        raise PipelineError(f"no {split} token records")
    return conversations
