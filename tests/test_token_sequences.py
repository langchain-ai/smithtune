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
