"""LiquidAI causal decoder, target masks and replay format. No AWS calls."""
import json
import os
from types import SimpleNamespace

import pytest

from smithtune.providers.base import PipelineError
from smithtune.providers.baseten.sampling_formats import parse_completion
from smithtune.providers.sagemaker import MODEL_SPECS
from smithtune.rendering import load_training_renderer, resolve_rendering_model
from smithtune.training.engines import LFM_DECODER, resolve_recipe
from smithtune.training.hf_sft import Example, _loss, configure_lora, enable_chunked_loss
from smithtune.training.inference import verify_loaded_adapter


PROFILES = ("lfm2p5-350m", "lfm2p5-1p2b-instruct")


def tiny_lfm():
    from transformers import Lfm2Config, Lfm2ForCausalLM

    config = Lfm2Config(
        vocab_size=32, hidden_size=16, intermediate_size=32, num_hidden_layers=2,
        num_attention_heads=2, num_key_value_heads=1, full_attn_idxs=[1],
        max_position_embeddings=128, block_auto_adjust_ff_dim=False,
    )
    return Lfm2ForCausalLM(config)


@pytest.mark.parametrize("targets", ["attention", "all-linear"])
def test_lfm_lora_and_chunked_update_reload(targets, tmp_path):
    torch = pytest.importorskip("torch")
    peft = pytest.importorskip("peft")
    from copy import deepcopy

    model = tiny_lfm()
    base = deepcopy(model)
    adapter = configure_lora(model, 2, targets, decoder=LFM_DECODER)
    names = {n.split(".lora_")[0].split(".layers.")[1].split(".", 1)[1]
             for n, p in adapter.named_parameters() if p.requires_grad}
    assert names == set(LFM_DECODER.target_sets[targets])
    assert ("conv.out_proj" in names) == (targets == "all-linear")
    sample = Example([1, 6, 7, 5, 8, 2], [-100, -100, 7, -100, 8, 2])
    expected = _loss(adapter, sample, "cpu").detach()
    enable_chunked_loss(adapter)
    loss = _loss(adapter, sample, "cpu")
    torch.testing.assert_close(loss, expected)
    loss.backward()
    torch.optim.AdamW(adapter.parameters(), lr=0.001).step()
    adapter.save_pretrained(tmp_path, save_embedding_layers=False)
    reloaded = peft.PeftModel.from_pretrained(base, tmp_path)
    verify_loaded_adapter(reloaded, tmp_path)


def parse(text, stop="stop"):
    tokenizer = SimpleNamespace(decode=lambda tokens, **kw: text, encode=lambda *a, **kw: [2])
    return parse_completion(SimpleNamespace(tokenizer=tokenizer), MODEL_SPECS[PROFILES[0]], [1], stop)


def test_lfm_parallel_calls_and_content():
    result = parse("""Checking.<|tool_call_start|>[find(city='Paris', options={"list":[true, null]}, offset=-2), now()]<|tool_call_end|>""")
    assert result["content"] == "Checking." and result["sampling"]["format_valid"]
    first, second = result["tool_calls"]
    assert json.loads(first["function"]["arguments"]) == {"city": "Paris", "options": {"list": [True, None]}, "offset": -2}
    assert second["function"]["name"] == "now"
    assert not parse("unfinished", "length")["sampling"]["format_valid"]


@pytest.mark.parametrize("body", ["[bad(a=1,a=2)]", "[f(1)]", "[f(x=other())]", "[f(x=1e1000)]",
                                  "[f(**a)]", "[a.b()]", "[]", "[bad(", "[f(x={'a':1,'a':2})]"])
def test_lfm_malformed_calls_preserve_raw_output(body):
    text = f"<|tool_call_start|>{body}<|tool_call_end|>"
    result = parse(text)
    assert result["sampling"]["raw_text"] == text and not result["sampling"]["format_valid"]
    assert "tool_calls" not in result


@pytest.mark.skipif(os.getenv("SMITHTUNE_TOKENIZER_TESTS") != "1", reason="requires pinned LiquidAI assets")
@pytest.mark.parametrize("name", PROFILES)
def test_lfm_native_tool_and_text_roundtrip(name):
    spec = resolve_rendering_model(MODEL_SPECS[name])
    assert resolve_recipe(name).weight_revision == spec.tokenizer_revision
    renderer = load_training_renderer(spec)
    user = {"role": "user", "content": "Which books?"}
    arguments = {"title": "L'été", "count": 2, "options": {"stock": True}}
    call = {"role": "assistant", "content": "", "tool_calls": [{"type": "function", "id": "id1",
            "function": {"name": "books", "arguments": json.dumps(arguments)}}]}
    tools = [{"type": "function", "function": {"name": "books", "parameters": {"type": "object"}}}]
    result = {"role": "tool", "tool_call_id": "id1", "content": "context only"}
    answer = {"role": "assistant", "content": "Two books."}
    for history, target in [([user], call), ([user, call, result], answer)]:
        prompt = renderer.prompt_tokens(history, tools)
        datum, = renderer.render([*history, target], tools, final_target=True)
        assert datum.token_ids[:len(prompt)] == prompt
        assert not any(datum.token_weights[:len(prompt)]) and all(datum.token_weights[len(prompt):])
        ids = datum.token_ids[len(prompt):]
        stop = ids.index(renderer.tokenizer.eos_token_id)
        candidate = parse_completion(renderer, spec, ids[:stop + 1], "stop", tools=tools)
        assert candidate["sampling"]["format_valid"]
        if target is call:
            assert json.loads(candidate["tool_calls"][0]["function"]["arguments"]) == arguments
        else:
            assert candidate["content"] == answer["content"]
    call["tool_calls"][0]["function"]["name"] = "not-an-identifier"
    with pytest.raises(PipelineError, match="round-trip"):
        renderer.render([user, call], tools, final_target=True)


@pytest.mark.parametrize("name", PROFILES)
def test_lfm_cpu_job_train_reload_and_replay(tmp_path, name, monkeypatch):
    pytest.importorskip("peft")
    from transformers import AutoModelForCausalLM
    from smithtune import rendering
    from smithtune.providers import sagemaker
    from smithtune.training import hf_sft
    from smithtune.training.contracts import verify_artifact
    from tests.test_sagemaker import prepared, config, FakeAWS
    from tests.test_sagemaker_evaluation import REPLAY, fake_renderer

    spec = prepared(tmp_path, name)
    renderer = fake_renderer()
    monkeypatch.setattr(rendering, "load_training_renderer", lambda _: renderer)
    monkeypatch.setattr(hf_sft, "load_training_renderer", lambda _: renderer)
    calls = []

    def load(repo, **kwargs):
        calls.append((repo, kwargs["revision"]))
        model = tiny_lfm()
        model.config._name_or_path = model.name_or_path = repo
        return model

    monkeypatch.setattr(AutoModelForCausalLM, "from_pretrained", load)
    provider = sagemaker.SageMakerProvider(session_factory=lambda _: FakeAWS())
    settings = sagemaker.SageMakerSFTSettings(aws=config(instance_type="ml.m5.2xlarge"), device="cpu",
                                               max_epochs=1, batch_size=1)
    provider.train(tmp_path, tmp_path / "run", "cpu-lfm", settings, replay=REPLAY, confirm=True)
    hf_sft.run(tmp_path / "run/input", tmp_path / "model", tmp_path / "checkpoints")
    result, exported = verify_artifact(tmp_path / "model")
    assert exported == spec
    assert calls == [(spec.base_model, spec.tokenizer_revision)] * 2
    assert result["evaluation"] == {"status": "complete", "completed": 4, "total": 4}
