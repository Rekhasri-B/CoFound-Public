"""Tests for the accuracy fixes. Each one replays a real problem from your logs."""

import json
import sys
import types
from pathlib import Path

try:
    import chromadb  # noqa: F401
except ImportError:
    sys.modules["chromadb"] = types.ModuleType("chromadb")

import pytest
import requests

from app.agents import runner
from app.evaluation import metrics
from app.evidence import verifier
from app.llm import client
from app.schemas import Claim

IDEA = ("An AI-powered personalised learning platform for students in rural India. "
        "It provides regional language lessons, adaptive quizzes, AI-based learning "
        "recommendations, and student progress tracking.")


def _fake(*responses):
    """Scripted model: one response per call; the last one repeats."""
    calls = []
    def fake(system, user, **kw):
        calls.append({"user": user, **kw})
        r = responses[min(len(calls), len(responses)) - 1]
        if isinstance(r, Exception):
            raise r
        return r
    fake.calls = calls
    return fake


# ----------------------------------------------------------- runner: claims

def test_plain_string_claims_are_rescued_not_lost(monkeypatch):
    """The finance agent produced zero claims; models often return strings."""
    fake = _fake({"claims": ["Parents in small towns may pay a monthly fee for the app.",
                             "too short"], "analysis": {}})
    monkeypatch.setattr(runner.client, "call_llm_json", fake)
    out, _ = runner.run_agent("finance", IDEA, [], max_claims=5)
    assert [c.text for c in out.claims] == ["Parents in small towns may pay a monthly fee for the app."]
    assert out.claims[0].kind == "assumption"
    joined = " | ".join(out.warnings)
    assert "converted a plain-text claim" in joined and "not an object" in joined


def test_garbled_competitor_text_from_your_log_is_repaired():
    """last_claims.json: 'School Teachers - school teachers - School teachers provide ...'"""
    item = {"name": "School Teachers", "type": "school teachers",
            "explanation": "School teachers provide one-on-one personalized learning."}
    assert runner._dict_to_text(item) == "School teachers provide one-on-one personalized learning."
    assert runner._dict_to_text({"name": "Byju's", "explanation": "paid app"}) == "Byju's - paid app"


def test_claim_that_copies_the_idea_is_dropped(monkeypatch):
    """market-2 in your last run was the founder's feature list."""
    copy = ("The platform will offer regional language lessons, adaptive quizzes, "
            "AI-based learning recommendations, and student progress tracking.")
    good = "Families in villages with weak mobile networks may struggle to stream video lessons."
    monkeypatch.setattr(runner.client, "call_llm_json",
                        _fake({"claims": [{"text": copy, "kind": "assumption"},
                                          {"text": good, "kind": "assumption"}]}))
    out, _ = runner.run_agent("market", IDEA, [], max_claims=5)
    assert [c.text for c in out.claims][:1] == [good]
    assert any("repeats the startup idea" in w for w in out.warnings)


def test_real_nonrepeating_claims_are_not_dropped():
    """No genuinely different claim from your logs may look like a copy of the idea."""
    real = json.loads((Path(__file__).parent / "real_claims.json").read_text())
    assert [r["id"] for r in real if runner._is_idea_copy(r["text"], IDEA)] == []


def test_model_is_asked_once_more_when_too_few_claims(monkeypatch):
    second = {"claims": [{"text": "Subscription fees may be hard to collect from low-income households.", "kind": "assumption"},
                         {"text": "Mobile data costs could limit how often students use the app.", "kind": "assumption"}]}
    fake = _fake({"claims": []}, second)
    monkeypatch.setattr(runner.client, "call_llm_json", fake)
    out, raw = runner.run_agent("finance", IDEA, [], max_claims=5)
    assert len(fake.calls) == 2 and "REJECTED" in fake.calls[1]["user"]
    assert [c.id for c in out.claims] == ["finance-1", "finance-2"]
    assert any("asked once more" in w for w in out.warnings) and "retry_response" in raw


def test_enough_claims_means_no_second_call(monkeypatch):
    ok = {"claims": [{"text": "Rural families may lack reliable electricity for evening study.", "kind": "assumption"},
                     {"text": "Local teachers might resist tools they did not choose.", "kind": "assumption"}]}
    fake = _fake(ok)
    monkeypatch.setattr(runner.client, "call_llm_json", fake)
    runner.run_agent("market", IDEA, [], max_claims=5)
    assert len(fake.calls) == 1


def test_second_attempt_failure_is_reported_not_raised(monkeypatch):
    monkeypatch.setattr(runner.client, "call_llm_json",
                        _fake({"claims": []}, runner.client.LLMInvalidJSON("bad")))
    out, _ = runner.run_agent("market", IDEA, [])
    assert out.claims == [] and any("Second attempt failed" in w for w in out.warnings)


def test_empty_claims_are_built_from_analysis_for_finance(monkeypatch):
    fake = _fake({"claims": [], "analysis": {
        "revenue_model": ["Monthly subscription paid by parents"],
        "pricing_strategy": ["Low entry price with a free trial month"],
        "cost_drivers": ["Cloud hosting and content creation staff"]}})
    monkeypatch.setattr(runner.client, "call_llm_json", fake)
    out, _ = runner.run_agent("finance", IDEA, [], max_claims=5)
    assert len(out.claims) == 3 and all(c.kind == "assumption" for c in out.claims)
    assert any("built from the analysis" in w for w in out.warnings)


def test_max_claims_is_filled_into_the_role_prompt(monkeypatch):
    seen = {}
    monkeypatch.setattr(runner.client, "call_llm_json",
                        lambda system, user, **kw: seen.update(system=system) or {"claims": []})
    runner.run_agent("finance", IDEA, [], max_claims=4)
    assert "MAX_CLAIMS" not in seen["system"] and "never more than 4" in seen["system"]


# ----------------------------------------------------------------- critic

def _critic_target():
    return [Claim(id="finance-1", text="Revenue will come from subscriptions.",
                  agent="finance", kind="assumption")]


@pytest.mark.parametrize("bad", [
    "The claim that the startup idea is supported by the competitor is unsupported.",
    "The claim does not explicitly state that the platform will offer these features.",
])
def test_critiques_from_your_log_are_rejected(monkeypatch, bad):
    monkeypatch.setattr(runner.client, "call_llm_json", lambda s, u, **kw: {
        "weakness": "missing_evidence", "critique": bad, "needed_evidence": "A pilot."})
    out, _ = runner.run_agent("critic", IDEA, _critic_target(), max_claims=1)
    assert out.claims == [] and any("This only holds if" in w for w in out.warnings)


def test_correctly_formed_critique_is_kept(monkeypatch):
    monkeypatch.setattr(runner.client, "call_llm_json", lambda s, u, **kw: {
        "weakness": "hidden_assumption",
        "critique": "This only holds if rural families can pay a monthly fee.",
        "needed_evidence": "A willingness-to-pay survey of 50 households."})
    out, _ = runner.run_agent("critic", IDEA, _critic_target(), max_claims=1)
    assert len(out.claims) == 1 and out.claims[0].depends_on == ["finance-1"]


# --------------------------------------------------- optional JSON schema

def test_schema_is_sent_only_when_switched_on(monkeypatch):
    fake = _fake({"claims": []})
    monkeypatch.setattr(runner.client, "call_llm_json", fake)
    monkeypatch.setattr(runner, "MODEL_NAME", "qwen2.5:3b")

    monkeypatch.setattr(runner, "USE_JSON_SCHEMA", False)
    runner.run_agent("technical", IDEA, [])
    assert "schema" not in fake.calls[0]

    monkeypatch.setattr(runner, "USE_JSON_SCHEMA", True)
    fake.calls.clear()
    runner.run_agent("technical", IDEA, [])
    schema = fake.calls[0]["schema"]
    assert set(schema["properties"]) == {"claims", "analysis", "risks", "uncertainties"}
    assert set(schema["properties"]["analysis"]["properties"]) == {"technology_requirements", "technical_risks"}
    assert schema["properties"]["claims"]["items"]["properties"]["kind"]["enum"] == ["assumption", "estimate", "fact"]

    monkeypatch.setattr(runner, "MODEL_NAME", "qwen3:1.7b")      # never with qwen3
    fake.calls.clear()
    runner.run_agent("technical", IDEA, [])
    assert "schema" not in fake.calls[0]


# --------------------------------------------------------------- verifier

def _verify(monkeypatch, claim, passage, answer_status="supported"):
    monkeypatch.setattr(verifier.client, "call_llm_json", lambda s, u, **kw: {
        "status": answer_status, "used_passages": [0], "quote": passage, "reason": "model said so"})
    c = Claim(id="t", text=claim, agent="test", kind="fact")
    return verifier.verify_claim(c, hits=[{"text": passage, "title": "t"}])


def test_video_lessons_and_live_teacher_support_is_only_partial(monkeypatch):
    """Your log, calls 2 and 9: the 1.5B model said 'supported' both times."""
    c = _verify(monkeypatch, "The platform offers video lessons and live teacher support.",
                "The platform provides recorded video lessons for students.")
    assert c.status == "partially_supported" and "live teacher support" in c.reason


def test_adaptive_quizzes_is_only_partial_even_if_the_model_says_supported(monkeypatch):
    c = _verify(monkeypatch, "The platform provides regional language lessons and adaptive quizzes.",
                "The platform provides educational lessons in regional languages for students.")
    assert c.status == "partially_supported"


@pytest.mark.parametrize("claim,passage", [
    ("The platform provides lessons in regional languages.",
     "The learning platform provides educational lessons in several regional languages to support local students."),
    ("The platform was launched in 2023.", "The platform was officially launched in 2023."),
    ("Students and teachers use the platform every day.",
     "Students and teachers use the platform every day in many schools."),
])
def test_fully_supported_claims_stay_supported(monkeypatch, claim, passage):
    assert _verify(monkeypatch, claim, passage).status == "supported"


def test_find_unsupported_parts_ignores_short_parts_and_single_statements():
    assert verifier.find_unsupported_parts("It supports Hindi and Tamil.", ["Hindi is supported."]) == []
    assert verifier.find_unsupported_parts("No joins here at all.", ["Anything."]) == []


def test_prompt_example_is_not_a_test_case():
    """The old prompt contained the exact 'adaptive quizzes' test sentence."""
    assert "adaptive quizzes" not in verifier.VERIFY_SYSTEM


# ----------------------------------------------------------------- client

def test_model_not_found_gives_a_helpful_message(monkeypatch):
    class Bad:
        status_code = 404
        text = ""
        def json(self): return {"error": "model 'qwen2.5:7b' not found, try pulling it first"}
        def raise_for_status(self):
            raise requests.exceptions.HTTPError("404", response=self)
    monkeypatch.setattr(client.requests, "post", lambda *a, **k: Bad())
    monkeypatch.setattr(client, "LOG_PATH", Path("/tmp/cofound_test_calls.jsonl"))
    with pytest.raises(client.LLMError, match="ollama pull"):
        client.call_llm("s", "u")


# ---------------------------------------------------------------- metrics

def test_metrics_count_copies_and_empty_agents():
    good = Claim(id="m-1", text="Weak mobile networks may stop students streaming video.", agent="market", kind="assumption")
    copy = Claim(id="m-2", text="The platform will offer regional language lessons, adaptive quizzes, AI-based learning recommendations, and student progress tracking.", agent="market", kind="assumption")
    out = runner.AgentOutput(agent="market", claims=[good, copy], warnings=["x asked once more"])
    r = metrics.agent_report(out, IDEA)
    assert r["n_claims"] == 2 and r["idea_copy_rate"] == 0.5 and r["retried"] and not r["empty"]
    assert metrics.agent_report(runner.AgentOutput(agent="finance", claims=[]), IDEA)["empty"]
    s = metrics.summarise([r, metrics.agent_report(runner.AgentOutput(agent="finance", claims=[]), IDEA)])
    assert s["empty_agent_rate"] == 0.5


def test_cross_agent_duplicates_are_counted():
    a = Claim(id="a-1", text="The platform could benefit from partnerships with NGOs to enhance its reach.", agent="market", kind="assumption")
    b = Claim(id="b-1", text="The platform could benefit from partnerships with local NGOs to enhance its reach.", agent="competitor", kind="assumption")
    outs = [runner.AgentOutput(agent="market", claims=[a]), runner.AgentOutput(agent="competitor", claims=[b])]
    assert metrics.cross_agent_duplicates(outs) == 1


# ------------------------------------------- patch 2: your run_experiment output

def test_competitor_gaps_about_the_startup_are_not_turned_into_claims(monkeypatch):
    """competitor-2 and -4 in your last run: 'The startup's platform lacks ...'
    came from the competitor_gaps list and skipped the self-description filter."""
    fake = _fake({
        "claims": [{"text": "The startup's platform lacks a robust system for tracking progress.", "kind": "fact"}],
        "analysis": {
            "existing_alternatives": [
                "Free video lessons: students learn at their own pace but get no personal feedback.",
                "School teachers: teachers give personal feedback but have little technology."],
            "competitor_gaps": [
                "The startup's platform lacks a robust system for tracking student progress.",
                "The startup's adaptive quizzes are not as effective as those of competitors."]}})
    monkeypatch.setattr(runner.client, "call_llm_json", fake)
    out, _ = runner.run_agent("competitor", IDEA, [], max_claims=5)
    assert len(out.claims) == 2
    assert not any(c.text.lower().startswith(runner.SELF_SUBJECTS) for c in out.claims)
    assert sum("Dropped self-description" in w for w in out.warnings) >= 3


def test_timeout_comes_from_config(monkeypatch):
    seen = {}
    def post(url, json=None, timeout=None):
        seen["timeout"] = timeout
        class R:
            def raise_for_status(self): pass
            def json(self): return {"message": {"content": "{}"}, "done_reason": "stop"}
        return R()
    monkeypatch.setattr(client.requests, "post", post)
    monkeypatch.setattr(client, "LOG_PATH", Path("/tmp/cofound_test_calls.jsonl"))
    monkeypatch.setattr(client, "OLLAMA_TIMEOUT", 900)
    client.call_llm("s", "u")
    assert seen["timeout"] == 900


# ------------------------------------------------------------- patch 3

def test_schema_forbids_empty_claims_and_limits_length(monkeypatch):
    fake = _fake({"claims": []})
    monkeypatch.setattr(runner.client, "call_llm_json", fake)
    monkeypatch.setattr(runner, "MODEL_NAME", "qwen2.5:3b")
    monkeypatch.setattr(runner, "USE_JSON_SCHEMA", True)
    runner.run_agent("competitor", IDEA, [], max_claims=4)
    props = fake.calls[0]["schema"]["properties"]
    assert props["claims"]["minItems"] == 1 and props["claims"]["maxItems"] == 4
    alt = props["analysis"]["properties"]["existing_alternatives"]
    assert alt["minItems"] == 1 and alt["maxItems"] == 5


def test_kind_definitions_tell_the_model_to_label_outside_world_statements_as_facts():
    from app.agents.prompts import COMMON_RULES
    assert "a report could confirm or contradict" in COMMON_RULES
    assert "requires validation" not in COMMON_RULES


# ------------------------------------------------------------- patch 4 (schema run)

def test_placeholder_tail_from_your_schema_run_is_stripped(monkeypatch):
    fake = _fake({"claims": [
        {"text": "Private tutors in rural India often lack the AI capabilities to personalise lessons: A specific analytical statement", "kind": "assumption"},
        {"text": "Online platforms in India often do not offer lessons in regional languages: A specific analytical statement.", "kind": "assumption"}]})
    monkeypatch.setattr(runner.client, "call_llm_json", fake)
    out, _ = runner.run_agent("competitor", IDEA, [], max_claims=5)
    assert len(out.claims) == 2
    assert not any("analytical statement" in c.text.lower() for c in out.claims)
    assert out.claims[0].text.endswith("personalise lessons")


def test_name_only_fragments_are_not_turned_into_claims(monkeypatch):
    """competitor-5 in your schema run: the 3-word 'Private tutoring services' became a fact."""
    fake = _fake({"claims": [], "analysis": {
        "existing_alternatives": ["Private tutoring services", "Online educational platforms in India",
                                  "Government portals offer basic courses but little personalisation for learners."],
        "competitor_gaps": ["Lack of AI personalization and adaptability"]}})
    monkeypatch.setattr(runner.client, "call_llm_json", fake)
    out, _ = runner.run_agent("competitor", IDEA, [], max_claims=5)
    texts = [c.text for c in out.claims]
    assert "Private tutoring services" not in texts and "Online educational platforms in India" not in texts
    assert any(t.startswith("Government portals") for t in texts)


@pytest.mark.parametrize("agent,text,given,expected", [
    ("market", "Rural Indian students often lack access to quality education resources.", "assumption", "fact"),
    ("competitor", "Private tutors in rural India often lack the AI capabilities to personalise lessons.", "assumption", "fact"),
    ("market", "Rural families may not afford a monthly fee.", "assumption", "assumption"),            # a guess
    ("market", "The startup will cater to rural students who lack access to education.", "assumption", "assumption"),
    ("competitor", "Government portals offer less personalisation than the startup's platform.", "assumption", "assumption"),
    ("finance", "Hosting costs are high for video streaming in India.", "assumption", "assumption"),    # not an outside-world agent
    ("technical", "Cloud servers in India cost less than in Europe.", "assumption", "assumption"),
])
def test_promote_kind(agent, text, given, expected):
    assert runner.promote_kind(agent, text, given) == expected


def test_market_statement_labelled_assumption_reaches_the_verifier(monkeypatch):
    """Your schema run: all 5 market claims were 'assumption', so nothing was verified."""
    fake = _fake({"claims": [
        {"text": "Rural Indian students often lack access to quality education resources.", "kind": "assumption"},
        {"text": "Rural families may not afford a monthly fee.", "kind": "assumption"},
        {"text": "Mobile data in villages is often too slow to stream video lessons.", "kind": "WRONG"}]})
    monkeypatch.setattr(runner.client, "call_llm_json", fake)
    out, _ = runner.run_agent("market", IDEA, [], max_claims=5)
    assert [c.kind for c in out.claims] == ["fact", "assumption", "assumption"]   # invalid kind is NOT promoted
    assert any("so that it can be checked" in w for w in out.warnings)


def test_banned_phrase_is_no_longer_named_in_the_prompt():
    from app.agents.prompts import COMMON_RULES, ROLES
    assert "specific analytical statement" not in COMMON_RULES.lower()
    assert "constraints" in ROLES["technical"] and "CURRENT situation" in ROLES["market"]


def test_metrics_report_checkable_and_short_claims():
    claims = [Claim(id="c-1", text="Private tutoring services", agent="competitor", kind="fact"),
              Claim(id="c-2", text="Government portals offer basic courses but little personalisation.", agent="competitor", kind="assumption")]
    r = metrics.agent_report(runner.AgentOutput(agent="competitor", claims=claims), IDEA)
    assert r["checkable_rate"] == 0.5 and r["short_claim_rate"] == 0.5 and r["placeholder_leak"] == 0


def test_name_only_claim_written_by_the_model_is_dropped(monkeypatch):
    fake = _fake({"claims": [{"text": "Private tutoring services", "kind": "fact"},
                             {"text": "Private tutors often charge more than rural families can pay.", "kind": "assumption"},
                             {"text": "Free video lessons exist but give no personal feedback.", "kind": "assumption"}]})
    monkeypatch.setattr(runner.client, "call_llm_json", fake)
    out, _ = runner.run_agent("competitor", IDEA, [], max_claims=5)
    assert [c.text for c in out.claims][0].startswith("Private tutors often")
    assert any("too short to be a claim" in w for w in out.warnings)
