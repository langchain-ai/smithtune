"""Llama 3.2 and Ministral 3 native text SFT, tool calls and replay."""
from dataclasses import replace
import json
import os
from types import SimpleNamespace

import pytest

from smithtune.providers.base import PipelineError
from smithtune.providers.baseten.sampling_formats import parse_completion
from smithtune.providers.sagemaker import MODEL_SPECS
from smithtune.rendering import load_training_renderer, resolve_rendering_model
from smithtune.training.engines import resolve_recipe
from smithtune.training.hf_sft import Example, _loss, configure_lora, enable_chunked_loss

LLAMA = "llama3p2-1b-instruct"
MINISTRAL = "ministral3-3b-instruct"
PROFILES = [LLAMA, "llama3p2-3b-instruct", MINISTRAL]
TOOLS = [{"type": "function", "function": {"name": "books", "parameters": {"type": "object"}}}]


def tiny_model(name):
    from transformers import (LlamaConfig, LlamaForCausalLM, Ministral3Config, Mistral3Config,
                              Mistral3ForConditionalGeneration, PixtralVisionConfig)

    dims = dict(hidden_size=16, intermediate_size=32, num_hidden_layers=1, num_attention_heads=2, head_dim=8)
    text = dict(**dims, vocab_size=32, num_key_value_heads=1)
    if name == MINISTRAL:
        return Mistral3ForConditionalGeneration(Mistral3Config(
            vision_config=PixtralVisionConfig(**dims, image_size=16, patch_size=8),
            text_config=Ministral3Config(**text), image_token_index=31,
        ))
    return LlamaForCausalLM(LlamaConfig(**text))


@pytest.mark.parametrize("name", [LLAMA, MINISTRAL])
@pytest.mark.parametrize("targets", ["attention", "all-linear"])
def test_decoder_scope_and_chunked_loss(name, targets):
    torch = pytest.importorskip("torch")
    pytest.importorskip("peft")
    decoder = resolve_recipe(name).decoder
    adapter = configure_lora(tiny_model(name), 2, targets, decoder=decoder)
    trainable = [key for key, param in adapter.named_parameters() if param.requires_grad]
    assert all(decoder.module_scope in key and ".lora_" in key and "vision" not in key for key in trainable)
    assert {key.split(".lora_")[0].split(".")[-1] for key in trainable} == set(decoder.target_sets[targets])
    sample = Example([1, 6, 7, 5, 8, 2], [-100, -100, 7, -100, 8, 2])
    expected = _loss(adapter, sample, "cpu").detach()
    enable_chunked_loss(adapter)
    torch.testing.assert_close(_loss(adapter, sample, "cpu"), expected)


def parse(name, text, reason="stop"):
    tokenizer = SimpleNamespace(decode=lambda tokens, **kw: text, encode=lambda *a, **kw: [2])
    return parse_completion(SimpleNamespace(tokenizer=tokenizer), MODEL_SPECS[name], [1], reason, tools=TOOLS)


def test_tool_formats():
    assert parse(LLAMA, '{"answer":42}')["content"] == '{"answer":42}'
    assert parse(LLAMA, '{"name":"books","parameters":{}}')["tool_calls"][0]["function"]["name"] == "books"
    text = 'Checking.[TOOL_CALLS]books[ARGS]{"text":"[TOOL_CALLS]"}[TOOL_CALLS]other[ARGS]{}'
    result = parse(MINISTRAL, text)
    assert result["content"] == "Checking."
    first, second = result["tool_calls"]
    assert json.loads(first["function"]["arguments"]) == {"text": "[TOOL_CALLS]"}
    assert second["function"]["name"] == "other"
    assert not parse(MINISTRAL, text, "length")["sampling"]["format_valid"]


@pytest.mark.parametrize("name,text", [
    (LLAMA, '{"name":"books","parameters":{"x":1,"x":2}}'),
    (LLAMA, '{"name":"books","parameters":[]}'),
    (LLAMA, '{"name":"books","arguments":{}}'),
    (LLAMA, '{"function":"books","parameters":{}}'),
    (LLAMA, '{"name":"books","parameters":{}'),
    (MINISTRAL, "[TOOL_CALLS]books"),
    (MINISTRAL, '[TOOL_CALLS]books[ARGS]{"n":NaN}'),
    (MINISTRAL, "[TOOL_CALLS]books[ARGS]{} extra"),
    (MINISTRAL, "[TOOL_CALLS]books[ARGS]{}[TOOL_CALLS]"),
])
def test_malformed_calls_keep_raw_output(name, text):
    result = parse(name, text)
    assert not result["sampling"]["format_valid"] and result["sampling"]["raw_text"] == text
    assert "tool_calls" not in result


@pytest.mark.skipif(os.getenv("SMITHTUNE_TOKENIZER_TESTS") != "1", reason="requires pinned tokenizer assets")
@pytest.mark.parametrize("name", PROFILES)
def test_pinned_history_mask_and_tool_roundtrip(name):
    model = resolve_rendering_model(MODEL_SPECS[name])
    assert resolve_recipe(name).weight_revision == model.tokenizer_revision
    version = model.rendering_version.split(";")
    version[1] = "date=2000-03-01"
    spec = replace(model, rendering_version=";".join(version))
    renderer = load_training_renderer(spec)
    from smithtune.training.evaluation import stop_token_ids

    stops = stop_token_ids(renderer, spec)
    assert stops == ([2] if name == MINISTRAL else [128009, 128008, 128001])
    user = {"role": "user", "content": "Find a book."}
    args = {"title": "L'été en France", "filter": {"stock": True}}
    call = {"type": "function", "id": "id1", "function": {"name": "books", "arguments": json.dumps(args)}}
    request = {"role": "assistant", "content": "", "tool_calls": [call]}
    result = {"role": "tool", "tool_call_id": "id1", "content": "available now"}
    answer = {"role": "assistant", "content": "One book available.", "tool_calls": []}
    for history, target in [([user], request), ([user, request, result], answer)]:
        prompt = renderer.prompt_tokens(history, TOOLS)
        decoded = renderer.tokenizer.decode(prompt)
        assert ("2000-03-01" if name == MINISTRAL else "01 Mar 2000") in decoded
        assert "Find a book." in decoded and "books" in decoded
        datum, = renderer.render([*history, target], TOOLS, final_target=True)
        assert datum.token_ids[:len(prompt)] == prompt
        ids = datum.token_ids[len(prompt):]
        assert datum.token_weights == [0.0] * len(prompt) + [1.0] * len(ids)
        assert ids[-1] == renderer.tokenizer.eos_token_id
        candidate = parse_completion(renderer, spec, ids, "stop", tools=TOOLS)
        if target is request:
            assert json.loads(candidate["tool_calls"][0]["function"]["arguments"]) == args
        else:
            assert candidate["content"] == answer["content"] and "available now" in decoded
    for stop in stops:
        assert parse_completion(renderer, spec, [*ids[:-1], stop], "stop")["content"] == answer["content"]
    assert isinstance(call["function"]["arguments"], str)
    renderer.render([user, answer], [], final_target=True)
    blocked = [dict(m, content=[{"type": "text", "text": m["content"][:2]},
                                {"type": "text", "text": m["content"][2:]}]) for m in (user, result, answer)]
    assert renderer.render([blocked[0], request, *blocked[1:]], TOOLS) == renderer.render(
        [user, request, result, answer], TOOLS,
    )
    assert isinstance(blocked[0]["content"], list)
    with pytest.raises(PipelineError, match="only text"):
        renderer.prompt_tokens([dict(user, content=[{"type": "image"}])])
    for extended in [dict(request, content="Checking."), dict(request, tool_calls=[call, dict(call, id="id2")])]:
        if name == MINISTRAL:
            renderer.render([user, extended], TOOLS, final_target=True)
        else:
            with pytest.raises(PipelineError, match="single tool call"):
                renderer.render([user, extended], TOOLS, final_target=True)


def test_preparation_metadata_checks_without_tokenizer_download():
    from smithtune.rendering import rendering_version
    from smithtune.training.instruct import InstructRenderer

    spec = MODEL_SPECS[LLAMA]
    version = rendering_version(spec)
    assert rendering_version(replace(spec, rendering_version=version)) == version
    with pytest.raises(PipelineError, match="date"):
        rendering_version(replace(spec, rendering_version="no-date"))
    with pytest.raises(PipelineError, match="implementation"):
        load_training_renderer(replace(spec, rendering_version=version + "-changed"))
    with pytest.raises(PipelineError, match="template differs"):
        InstructRenderer(replace(spec, template_sha256="f" * 64), SimpleNamespace(get_chat_template=lambda: "other"))


@pytest.mark.parametrize("name", [LLAMA, MINISTRAL])
def test_rejects_rewritten_history_and_dropped_text(name):
    from smithtune.training.instruct import InstructRenderer

    history = [{"role": "user", "content": "Hello"}]
    target = {"role": "assistant", "content": "Two words"}
    tokenizer = SimpleNamespace(eos_token_id=2, encode=lambda *args, **kw: [2], decode=lambda *args, **kw: "Twowords")
    renderer = InstructRenderer(MODEL_SPECS[name], tokenizer)
    tokenizer.apply_chat_template = lambda messages, **kw: [1] if len(messages) == 1 else [4, 3, 2]
    with pytest.raises(PipelineError, match="prefix"):
        renderer.render([*history, target], final_target=True)
    tokenizer.apply_chat_template = lambda messages, **kw: [1] if len(messages) == 1 else [1, 3, 2]
    with pytest.raises(PipelineError, match="round-trip"):
        renderer.render([*history, target], final_target=True)
