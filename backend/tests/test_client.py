import json
import pytest
import requests

from app.llm import client


class FakeResp:
    def __init__(self, data): self._d = data
    def raise_for_status(self): pass
    def json(self): return self._d


def _ok(text, **extra):
    return FakeResp({"message": {"content": text, **extra.pop("message", {})},
                     "done_reason": "stop", "prompt_eval_count": 10, "eval_count": 5, **extra})


@pytest.fixture(autouse=True)
def tmp_log(tmp_path, monkeypatch):
    monkeypatch.setattr(client, "LOG_PATH", tmp_path / "calls.jsonl")
    return tmp_path / "calls.jsonl"


def test_payload_has_context_budget_and_json_format(monkeypatch):
    sent = {}
    def post(url, json=None, timeout=None):
        sent.update(json); return _ok('{"a": 1}')
    monkeypatch.setattr(client.requests, "post", post)
    assert client.call_llm_json("sys", "usr", num_predict=300) == {"a": 1}
    assert sent["format"] == "json" and sent["think"] is False
    assert sent["options"]["num_ctx"] == client.NUM_CTX and sent["options"]["num_predict"] == 300


def test_schema_is_passed_as_format(monkeypatch):
    sent = {}
    monkeypatch.setattr(client.requests, "post", lambda u, json=None, timeout=None: (sent.update(json), _ok("{}"))[1])
    client.call_llm("s", "u", schema={"type": "object"})
    assert sent["format"] == {"type": "object"}


def test_qwen3_gets_no_think_switch(monkeypatch):
    monkeypatch.setattr(client, "MODEL_NAME", "qwen3:1.7b")
    assert client._prepare_system("hello").endswith("/no_think")
    monkeypatch.setattr(client, "MODEL_NAME", "qwen2.5:3b")
    assert client._prepare_system("hello") == "hello"


def test_empty_response_raises_with_diagnostics(monkeypatch):
    monkeypatch.setattr(client.requests, "post", lambda *a, **k: FakeResp(
        {"message": {"content": "", "thinking": "x" * 900}, "done_reason": "length", "eval_count": 1200}))
    with pytest.raises(client.LLMEmptyResponse) as e:
        client.call_llm("s", "u")
    assert "length" in str(e.value) and "900" in str(e.value)


def test_connection_error_is_explained(monkeypatch):
    def post(*a, **k): raise requests.exceptions.ConnectionError()
    monkeypatch.setattr(client.requests, "post", post)
    with pytest.raises(client.LLMUnavailable, match="ollama serve"):
        client.call_llm("s", "u")


def test_retry_changes_seed_and_temperature_then_succeeds(monkeypatch):
    calls = []
    def post(url, json=None, timeout=None):
        calls.append((json["options"]["temperature"], json["options"]["seed"]))
        return _ok("") if len(calls) == 1 else (_ok("not json") if len(calls) == 2 else _ok('{"ok": true}'))
    monkeypatch.setattr(client.requests, "post", post)
    assert client.call_llm_json("s", "u") == {"ok": True}
    assert calls[0] == (0.0, 42) and calls[1] == (0.3, 43) and calls[2] == (0.3, 44)


def test_gives_up_with_clear_error_and_is_a_valueerror(monkeypatch):
    monkeypatch.setattr(client.requests, "post", lambda *a, **k: _ok("[1, 2]"))
    with pytest.raises(ValueError, match="not an object"):
        client.call_llm_json("s", "u", retries=1)


def test_every_call_is_logged_with_done_reason(monkeypatch, tmp_log):
    monkeypatch.setattr(client.requests, "post", lambda *a, **k: _ok('{"a": 1}'))
    client.call_llm("s", "u")
    rec = json.loads(tmp_log.read_text().splitlines()[0])
    assert rec["done_reason"] == "stop" and rec["output_tokens"] == 5 and "thinking_chars" in rec
