"""vLLM server wrapper. No network, no GPU."""

import json
from types import SimpleNamespace

import pytest

from pathfinder.pathfinder.api import DeepSeekAPI, VLLMServerAPI
from pathfinder.pathfinder.loader import get_api_model



class FakeCompletions:
    def __init__(self, replies):
        self.replies = list(replies)
        self.requests = []

    def create(self, **kwargs):
        self.requests.append(kwargs)
        finish, content, extra = self.replies.pop(0)
        message = SimpleNamespace(content=content, model_extra=extra)
        return SimpleNamespace(
            choices=[SimpleNamespace(finish_reason=finish, message=message)],
            usage=SimpleNamespace(prompt_tokens=10, completion_tokens=5),
        )


def make(name, replies, thinking="enabled", log=None, monkeypatch=None):
    if monkeypatch:
        monkeypatch.setenv("DEEPSEEK_API_KEY", "x")
    model = get_api_model(name, 42)
    fake = FakeCompletions(replies)
    model.client = SimpleNamespace(chat=SimpleNamespace(completions=fake))
    model.thinking = thinking
    model.reasoning_log_path = log
    return model, fake


CHAT = [{"role": "user", "content": "How many coins?"}]


@pytest.mark.parametrize(
    "name",
    ["Qwen/Qwen3.6-27B-FP8", "deepseek-ai/some-model", "openai/gpt-oss-120b"],
)
def test_vllm_prefix_wins_over_provider_names(name):
    model = get_api_model("vllm-" + name, 42)
    assert type(model) is VLLMServerAPI
    assert model.model_name == name


def test_server_address_comes_from_environment(monkeypatch):
    monkeypatch.setenv("VLLM_BASE_URL", "http://127.0.0.1:12345/v1")
    assert "127.0.0.1:12345" in str(get_api_model("vllm-q", 42).client.base_url)


@pytest.mark.parametrize("thinking, flag", [("enabled", True), ("disabled", False)])
def test_thinking_switch_uses_the_chat_template(thinking, flag):
    model, fake = make("vllm-q", [("stop", "Answer: 4", {})], thinking)
    model._request_with_retry(CHAT, 1.0, 0.95, 1000)
    request = fake.requests[0]
    assert request["extra_body"] == {"chat_template_kwargs": {"enable_thinking": flag}}
    assert (request["temperature"], request["top_p"]) == (1.0, 0.95)


@pytest.mark.parametrize("field", ["reasoning", "reasoning_content"])
def test_reasoning_is_logged_under_both_field_names(field, tmp_path):
    log = tmp_path / "reasoning.jsonl"
    model, _ = make("vllm-q", [("stop", "Answer: 4", {field: "I think"})], log=str(log))
    assert model._request_with_retry(CHAT, 1.0, 1.0, 1000) == "Answer: 4"
    record = json.loads(log.read_text())
    assert record["reasoning"] == "I think"
    assert record["response"] == "Answer: 4"


def test_reply_cut_off_while_thinking_is_retried():
    model, fake = make(
        "vllm-q", [("length", None, {"reasoning": "..."}), ("stop", "Answer: 4", {})]
    )
    assert model._request_with_retry(CHAT, 1.0, 1.0, 1000) == "Answer: 4"
    assert len(fake.requests) == 2


def test_deepseek_request_is_unchanged(monkeypatch, tmp_path):
    log = tmp_path / "r.jsonl"
    model, fake = make(
        "deepseek-v4-pro",
        [("stop", "Answer: 4", {"reasoning_content": "hm"})],
        log=str(log),
        monkeypatch=monkeypatch,
    )
    assert type(model) is DeepSeekAPI
    model._request_with_retry(CHAT, 0.0, 1.0, 1000)
    assert fake.requests[0]["extra_body"] == {"thinking": {"type": "enabled"}}
    assert json.loads(log.read_text())["reasoning"] == "hm"


@pytest.mark.parametrize("name", ["vllm-q", "deepseek-v4-pro"])
def test_provider_sampling_sends_no_temperature(name, monkeypatch):
    # every call: also the importance ratings, which GovSim asks with temperature 0
    model, fake = make(name, [("stop", "Answer: 4", {})], monkeypatch=monkeypatch)
    model.provider_sampling = True
    model._request_with_retry(CHAT, 0.0, 1.0, 1000)
    assert not {"temperature", "top_p"} & set(fake.requests[0])


def test_provider_sampling_ollama(monkeypatch):
    pytest.importorskip("httpx")
    from tests.test_truncation_adversarial import make_ollama

    model, client = make_ollama([("stop", "Answer: 4"), ("stop", "Answer: 4")])
    model._request_with_retry(CHAT, 0.0, 1.0, 1000)
    assert client.requests[0]["options"]["temperature"] == 0.0
    model.provider_sampling = True
    model._request_with_retry(CHAT, 0.0, 1.0, 1000)
    assert not {"temperature", "top_p"} & set(client.requests[1]["options"])


def test_null_temperature_switches_provider_sampling_on():
    from simulation.main import configure_model

    settings = dict(thinking="enabled", truncation_pressure=True, reasoning_log_path=None)
    model = get_api_model("vllm-q", 42)
    configure_model(model, provider_sampling=True, **settings)
    assert model.provider_sampling is True
    with pytest.raises(ValueError):  # a transformers model cannot leave them out
        configure_model(SimpleNamespace(), provider_sampling=True, **settings)
