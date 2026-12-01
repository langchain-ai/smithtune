"""Tinker rendering and replay parsing with the pinned tml-renderers.

tml-renderers bundles its tokenizers, so these tests need no network access.
"""

import json
from dataclasses import replace

import pytest

from smithtune import rendering
from smithtune.providers.base import PipelineError
from smithtune.providers.tinker.provider import MODEL_SPECS
from smithtune.tml_rendering import TMLRenderer, configure_replay_reasoning, parse_completion, turn_has_reasoning


TOOLS = [{"type": "function", "function": {
    "name": "lookup", "description": "Look up a city.",
    "parameters": {"type": "object", "properties": {"city": {"type": "string"}, "days": {"type": "integer"}},
                   "required": ["city"]},
}}]
ARGUMENTS = '{"city":"Paris","days":2}'
MESSAGES = [
    {"role": "system", "content": "SYSTEM_CONTEXT"},
    {"role": "user", "content": "USER_ONE"},
    {"role": "assistant", "content": "", "reasoning_content": "FIRST_REASON",
     "tool_calls": [{"id": "call_1", "type": "function", "function": {"name": "lookup", "arguments": ARGUMENTS}}]},
    {"role": "tool", "tool_call_id": "call_1", "content": "TOOL_RESULT"},
    {"role": "assistant", "content": "SECOND_ANSWER"},
    {"role": "user", "content": "USER_TWO"},
    {"role": "assistant", "content": "FINAL_ANSWER", "reasoning_content": "FINAL_REASON"},
]
ASSISTANTS = [index for index, message in enumerate(MESSAGES) if message["role"] == "assistant"]


def _renderer(name):
    return TMLRenderer(MODEL_SPECS[name])


def _weighted(datum):
    start = datum.token_weights.index(1.0)
    assert set(datum.token_weights[:start]) == {0.0} and set(datum.token_weights[start:]) == {1.0}
    return start


@pytest.mark.parametrize("name", sorted(MODEL_SPECS))
@pytest.mark.parametrize("index", ASSISTANTS)
def test_each_target_trains_only_its_tokens_after_its_own_completion_prompt(name, index):
    renderer = _renderer(name)
    messages = MESSAGES[:index + 1]
    datum, = renderer.render(messages, tools=TOOLS, final_target=True)
    start = _weighted(datum)
    target = renderer.tokenizer.decode(datum.token_ids[start:])
    prompt, _ = renderer.completion(messages[:-1], TOOLS, thinking=turn_has_reasoning(messages))
    assert datum.token_ids[:start] == prompt
    assert target.endswith("<|im_end|>")
    for context in ("SYSTEM_CONTEXT", "USER_ONE", "TOOL_RESULT", "USER_TWO"):
        assert context not in target
    earlier = {"FIRST_REASON", "SECOND_ANSWER", "FINAL_ANSWER"} - {
        messages[-1].get("reasoning_content"), messages[-1].get("content"),
    }
    assert not any(text in target for text in earlier)
    if messages[-1].get("tool_calls"):
        # Recorded arguments are not re-serialized.
        assert "Paris" in target and "<tool_call>" in target


@pytest.mark.parametrize("name", ["nemotron-3-super-120b", "nemotron-3p5-lightning-30b"])
def test_nemotron_thinking_mode_follows_reasoning_in_the_targets_agent_turn(name):
    renderer = _renderer(name)
    plain = [*MESSAGES[:2], {"role": "assistant", "content": "PLAIN"}]
    datum, = renderer.render(plain, tools=TOOLS)
    assert renderer.tokenizer.decode(datum.token_ids[:_weighted(datum)]).endswith("<think></think>")
    # SECOND_ANSWER has no reasoning, but its turn began with a reasoning tool call.
    datum, = renderer.render(MESSAGES[:5], tools=TOOLS)
    start = _weighted(datum)
    assert renderer.tokenizer.decode(datum.token_ids[:start]).endswith("<think>\n")
    assert renderer.tokenizer.decode(datum.token_ids[start:]).startswith("</think>")
    datum, = renderer.render(MESSAGES, tools=TOOLS)
    assert renderer.tokenizer.decode(datum.token_ids[:_weighted(datum)]).endswith("<think>\n")


def test_lightning_uses_its_own_reasoning_layout():
    super_target, lightning_target = (
        (renderer := _renderer(name)).tokenizer.decode(
            (datum := renderer.render(MESSAGES, tools=TOOLS)[0]).token_ids[_weighted(datum):]
        )
        for name in ("nemotron-3-super-120b", "nemotron-3p5-lightning-30b")
    )
    assert "FINAL_REASON\n</think>\n" in super_target
    assert "FINAL_REASON</think>" in lightning_target


@pytest.mark.parametrize("policy,ending", [("omit", "<think></think>"), ("preserve", "<think>\n")])
def test_replay_prompt_follows_the_prepared_reasoning_policy(monkeypatch, policy, ending):
    renderer = _renderer("nemotron-3-super-120b")
    configure_replay_reasoning(renderer, policy)
    assert renderer.tokenizer.decode(renderer.prompt_tokens(MESSAGES[:2])).endswith(ending)
    monkeypatch.setattr(rendering, "load_training_renderer", lambda model: renderer)
    renderer.replay_thinking = None
    case = {"id": "c", "example_id": "e", "messages": MESSAGES[:2], "tools": TOOLS}
    accepted, _ = rendering.validate_replay_context([case], renderer.model, 8, reasoning_policy=policy)
    assert renderer.replay_thinking is (policy == "preserve") and len(accepted) == 1
    qwen = _renderer("qwen3p5-9b")
    before = qwen.prompt_tokens(MESSAGES[:2])
    configure_replay_reasoning(qwen, "omit")
    assert not qwen.thinking_switch and qwen.prompt_tokens(MESSAGES[:2]) == before


def _completion(renderer, messages):
    datum, = renderer.render(messages, tools=TOOLS)
    start = _weighted(datum)
    renderer.replay_thinking = turn_has_reasoning(messages) or not renderer.thinking_switch
    _, parser = renderer.completion(messages[:-1], TOOLS)
    return datum.token_ids[start:], parser


@pytest.mark.parametrize("name", sorted(MODEL_SPECS))
def test_parser_recovers_recorded_reasoning_content_and_tool_calls(name):
    renderer = _renderer(name)
    tokens, parser = _completion(renderer, MESSAGES[:3])
    candidate = parse_completion(renderer, parser, tokens, "stop")
    assert candidate["sampling"]["format_valid"], candidate
    assert candidate["reasoning_content"] == "FIRST_REASON" and candidate["content"] == ""
    call, = candidate["tool_calls"]
    # The parser's tool-call ID is kept, e.g. Kimi's functions.<name>:<index>.
    assert call["id"] and call["function"]["name"] == "lookup"
    assert json.loads(call["function"]["arguments"]) == json.loads(ARGUMENTS)
    tokens, parser = _completion(renderer, MESSAGES)
    candidate = parse_completion(renderer, parser, tokens, "stop")
    assert (candidate["content"], candidate["reasoning_content"]) == ("FINAL_ANSWER", "FINAL_REASON")
    # Tinker may return the completion without its matched stop token.
    assert parse_completion(renderer, parser, tokens[:-1], "stop")["sampling"]["format_valid"]


@pytest.mark.parametrize("name", sorted(MODEL_SPECS))
def test_parser_rejects_truncated_and_unclosed_output(name):
    renderer = _renderer(name)
    tokens, parser = _completion(renderer, MESSAGES)
    truncated = parse_completion(renderer, parser, tokens[:-3], "length")
    assert not truncated["sampling"]["format_valid"] and truncated["sampling"]["raw_text"]
    renderer.replay_thinking = True
    _, parser = renderer.completion(MESSAGES[:-1], TOOLS)
    unclosed = renderer.tokenizer.encode_ordinary("never closes") + renderer.stop()
    candidate = parse_completion(renderer, parser, unclosed, "stop")
    assert not candidate["sampling"]["format_valid"]
    assert candidate["sampling"]["parse_error"] == "unclosed reasoning channel"


def test_unsupported_and_mismatched_profiles_require_preparation_again():
    model = MODEL_SPECS["qwen3p8-27b"]
    with pytest.raises(PipelineError, match="prepare again"):
        TMLRenderer(replace(model, renderer="hf_prefix_nemotron3_super"))
    with pytest.raises(PipelineError, match="prepare again"):
        TMLRenderer(replace(model, tokenizer_model="Qwen/Qwen3.5-9B"))
    with pytest.raises(PipelineError, match="thinking_trace_history_mode"):
        TMLRenderer(replace(model, thinking_trace_history_mode="interleaved"))


def test_targets_must_be_final_assistant_messages_with_json_object_arguments():
    renderer = _renderer("qwen3p8-27b")
    with pytest.raises(PipelineError, match="one final assistant target"):
        renderer.render(MESSAGES, final_target=False)
    with pytest.raises(PipelineError, match="no assistant training targets"):
        renderer.render(MESSAGES[:2])
    bad = [*MESSAGES[:2], {"role": "assistant", "content": "", "tool_calls": [
        {"id": "c", "type": "function", "function": {"name": "lookup", "arguments": "[1]"}}]}]
    with pytest.raises(PipelineError, match="JSON object"):
        renderer.render(bad, tools=TOOLS)


def test_resolved_tinker_models_record_the_tml_identity_without_a_template_hash():
    model = rendering.resolve_rendering_model(MODEL_SPECS["nemotron-3p5-lightning-30b"])
    assert model.template_sha256 == "" and model.rendering_version.startswith("smithtune-tml-v1;tml-renderers==")
    assert isinstance(rendering.load_training_renderer(model), TMLRenderer)
    rendering.validate_reasoning_support(model)


@pytest.mark.parametrize("name", sorted(MODEL_SPECS))
def test_parser_joins_text_around_multiple_tool_calls(name):
    renderer = _renderer(name)
    calls = [{"id": f"c{index}", "type": "function", "function": {"name": "lookup", "arguments": '{"city":"Paris"}'}}
             for index in range(2)]
    messages = [*MESSAGES[:2], {"role": "assistant", "content": "Checking both.", "reasoning_content": "R",
                                "tool_calls": calls}]
    tokens, parser = _completion(renderer, messages)
    candidate = parse_completion(renderer, parser, tokens, "stop")
    assert candidate["sampling"]["format_valid"], candidate
    assert candidate["content"] == "Checking both." and len(candidate["tool_calls"]) == 2
