"""Per-target datums of one conversation merge into a single sequence only when they nest exactly."""

import pytest

from smithtune.hf_rendering import HFRenderer, TokenDatum
from smithtune.providers.base import PipelineError
from smithtune.providers.baseten import provider as baseten
from smithtune.rendering import TokenSequence, coalesce_nested_datums, expand_token_sequence
from tests.test_hf_rendering import MESSAGES, TOOLS, _tokenizer


def _per_target(renderer, tools=TOOLS):
    """What render_row_tokens produces: one datum per assistant, loss on that answer only."""
    return [renderer.render(MESSAGES[:index + 1], tools, final_target=True)[0]
            for index, message in enumerate(MESSAGES) if message["role"] == "assistant"]


def test_nested_targets_merge_into_the_native_all_assistant_rendering():
    renderer = HFRenderer(baseten.DEFAULT_MODEL, _tokenizer())
    datums = _per_target(renderer)
    assert len(datums) == 3
    [sequence] = coalesce_nested_datums(datums)
    whole = renderer.render(MESSAGES, TOOLS)[0]
    assert sequence.token_ids == whole.token_ids
    assert sequence.token_weights == whole.token_weights
    assert sequence.datum_ends == [len(datum.token_ids) for datum in datums]
    assert sum(sequence.token_weights) == sum(sum(datum.token_weights) for datum in datums)


def test_expansion_restores_every_original_datum():
    renderer = HFRenderer(baseten.DEFAULT_MODEL, _tokenizer())
    datums = _per_target(renderer)
    [sequence] = coalesce_nested_datums(datums)
    restored = expand_token_sequence(sequence)
    assert [(item.token_ids, item.token_weights) for item in restored] == [
        (datum.token_ids, datum.token_weights) for datum in datums]


def test_changed_tools_start_a_new_sequence():
    renderer = HFRenderer(baseten.DEFAULT_MODEL, _tokenizer())
    first, second, third = _per_target(renderer)
    without_tools = renderer.render(MESSAGES[:5], None, final_target=True)[0]
    sequences = coalesce_nested_datums([first, without_tools, third])
    assert [sequence.datum_ends for sequence in sequences] == [
        [len(first.token_ids)], [len(without_tools.token_ids)], [len(third.token_ids)]]
    assert coalesce_nested_datums([first, second, third])[0].datum_ends[1] == len(second.token_ids)


@pytest.mark.parametrize(("earlier", "later"), [
    # One token differs just before the answer, as when a template merges a boundary newline in history.
    (TokenDatum([1, 2, 3, 9], [0, 0, 0, 1]), TokenDatum([1, 2, 4, 9, 5, 6], [0, 0, 0, 0, 0, 1])),
    # The later datum also scores a token the earlier one covers.
    (TokenDatum([1, 2, 3], [0, 0, 1]), TokenDatum([1, 2, 3, 4], [0, 0, 1, 1])),
    # Identical tokens are not an extension.
    (TokenDatum([1, 2, 3], [0, 0, 1]), TokenDatum([1, 2, 3], [0, 1, 0])),
])
def test_non_nested_or_overlapping_datums_stay_separate(earlier, later):
    sequences = coalesce_nested_datums([earlier, later])
    assert [(item.token_ids, item.token_weights) for item in sequences] == [
        (earlier.token_ids, earlier.token_weights), (later.token_ids, later.token_weights)]
    assert all(len(item.datum_ends) == 1 for item in sequences)


def test_empty_and_malformed_inputs():
    assert coalesce_nested_datums([]) == []
    with pytest.raises(PipelineError, match="equal nonzero length"):
        coalesce_nested_datums([TokenDatum([1, 2], [1.0])])
    assert expand_token_sequence(TokenSequence([1, 2], [0.0, 1.0], [2]))[0].token_weights == [0.0, 1.0]


def _rows():
    from tests.binding_fixtures import bound_row

    def row(example_id):
        return bound_row({"messages": MESSAGES, "tools": TOOLS, "_source": {
            "example_id": example_id, "source_scope": "thread", "source_scope_id": example_id}})

    return {"train": [row("first"), row("second")], "validation": [row("held-out")]}


def test_token_files_round_trip_to_the_same_sequences_and_datums(tmp_path):
    from smithtune.rendering import render_row_tokens
    from smithtune.training.tokens import read_token_manifest, read_token_split, write_token_files

    model = baseten.DEFAULT_MODEL
    renderer = HFRenderer(model, _tokenizer())
    rows = _rows()
    manifest = write_token_files(rows, model, renderer, tmp_path / "tokens", prepared_sha256={"train.jsonl": "a" * 64})
    assert read_token_manifest(tmp_path / "tokens") == manifest
    datums = render_row_tokens(rows["train"][0], model, renderer=renderer)
    train = manifest["splits"]["train"]
    assert (train["conversations"], train["sequences"], train["targets"]) == (2, 2, 6)
    assert train["per_target_tokens"] == 2 * sum(len(datum.token_ids) for datum in datums)
    assert train["tokens"] == 2 * len(datums[-1].token_ids) == 2 * train["max_sequence_tokens"]
    assert train["supervised_tokens"] == 2 * sum(sum(datum.token_weights) for datum in datums)
    conversations = read_token_split(tmp_path / "tokens", "train", max_seq_len=model.training_context_limit)
    assert [len(conversation) for conversation in conversations] == [1, 1]
    [expected] = coalesce_nested_datums(datums)
    assert conversations[0][0] == expected
    assert [(item.token_ids, item.token_weights) for item in expand_token_sequence(conversations[1][0])] == [
        (datum.token_ids, datum.token_weights) for datum in datums]
    assert len(read_token_split(tmp_path / "tokens", "validation", max_seq_len=model.training_context_limit)) == 1


@pytest.mark.parametrize("change", [
    {"conversation": -1}, {"conversation": 1}, {"spans": []}, {"spans": [[2, 2]]}, {"spans": [[0, 10_000]]},
    {"spans": [[4, 6], [5, 7]]}, {"datum_ends": [3]}, {"datum_ends": [5, 3]}, {"input_ids": [1, -2, 3, 4, 5, 6, 7, 8]},
])
def test_malformed_token_records_are_rejected(tmp_path, change):
    from smithtune.artifacts import _jsonl_dump
    from smithtune.training.tokens import read_token_split

    record = {"conversation": 0, "example_id": "e", "input_ids": [1, 2, 3, 4, 5, 6, 7, 8], "spans": [[2, 4], [6, 8]],
              "datum_ends": [4, 8]}
    _jsonl_dump(tmp_path / "train.jsonl", [record])
    [[sequence]] = read_token_split(tmp_path, "train", max_seq_len=8)
    assert sequence.token_weights == [0, 0, 1, 1, 0, 0, 1, 1] and sequence.datum_ends == [4, 8]
    _jsonl_dump(tmp_path / "train.jsonl", [record | change])
    with pytest.raises(PipelineError, match="invalid train"):
        read_token_split(tmp_path, "train", max_seq_len=8)
    _jsonl_dump(tmp_path / "train.jsonl", [record])
    with pytest.raises(PipelineError, match="invalid train"):
        read_token_split(tmp_path, "train", max_seq_len=7)


def test_token_writer_applies_the_trainer_length_limit_per_target(tmp_path):
    from dataclasses import replace

    from smithtune.training.tokens import write_token_files

    model = replace(baseten.DEFAULT_MODEL, max_seq_len=64, trainer_max_seq_len=64)
    with pytest.raises(PipelineError, match="example first: rendered target exceeds max_seq_len"):
        write_token_files(_rows(), model, HFRenderer(model, _tokenizer()), tmp_path / "tokens", prepared_sha256={})
