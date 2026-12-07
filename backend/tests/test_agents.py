import json
from pathlib import Path

from app.agents import runner
from app.schemas import Claim

REAL = json.loads((Path(__file__).parent / "real_claims.json").read_text())


def _claims(rows, kind="assumption"):
    return [Claim(id=r["id"], text=r["text"], agent=r["agent"], kind=kind) for r in rows]


# ---------------------------------------------------------- duplicates

def test_real_duplicates_from_your_log_are_caught():
    """market-2/competitor-1, market-4/competitor-3, market-5/competitor-2
    were flagged in your review. Replay the real claims in agent order."""
    kept_texts, dropped = [], []
    for row in REAL:
        if runner.is_duplicate(row["text"], kept_texts):
            dropped.append(row["id"])
        else:
            kept_texts.append(row["text"])
    assert {"competitor-1", "competitor-2", "competitor-3"} <= set(dropped)
    # no false positives on the 14 genuinely different claims
    assert len(dropped) == 3


def test_is_duplicate_handles_empty_and_stopword_only_text():
    assert runner.is_duplicate("anything", []) is False
    assert runner.is_duplicate("the of and", ["the of and"]) is False  # nothing left to compare


# ------------------------------------------------------------ specialist

def test_specialist_does_not_see_prior_claims(monkeypatch):
    seen = {}
    def fake(system, user, **kw):
        seen["user"] = user
        return {"claims": []}
    monkeypatch.setattr(runner.client, "call_llm_json", fake)
    runner.run_agent("competitor", "my idea", _claims(REAL[:5]))
    assert "None yet." in seen["user"]
    assert REAL[0]["text"] not in seen["user"]


def test_specialist_cleans_model_output_and_reports_problems(monkeypatch):
    prior = _claims(REAL[:5])
    fake = {
        "claims": [
            {"text": REAL[3]["text"], "kind": "fact", "depends_on": []},            # copy of market-4
            {"text": "Existing apps charge monthly fees.", "kind": "WRONG",
             "depends_on": ["revenue_model"]},                                       # bad kind + invented dep
            "just a string",                                                         # not an object
            {"text": "A specific analytical statement", "kind": "fact"},             # placeholder
        ],
        "analysis": {
            "existing_alternatives": [{"name": "Byju's", "explanation": "paid app"}, "BharatLearn"],
            "made_up_field": ["x"],
        },
        "risks": ["r1", 5],
    }
    monkeypatch.setattr(runner.client, "call_llm_json", lambda s, u, **kw: fake)
    out, _ = runner.run_agent("market", "idea", prior)
    assert [c.id for c in out.claims] == ["market-1"]
    c = out.claims[0]
    assert c.kind == "assumption" and c.depends_on == []
    assert out.analysis.existing_alternatives == ["Byju's - paid app", "BharatLearn"]
    assert out.risks == ["r1"]
    joined = " | ".join(out.warnings)
    for expected in ["duplicate", "invalid kind", "invented dependencies",
                     "not an object", "unknown field", "converted", "dropped an item"]:
        assert expected in joined, expected


def test_analysis_missing_is_reported(monkeypatch):
    monkeypatch.setattr(runner.client, "call_llm_json", lambda s, u, **kw: {"claims": []})
    out, _ = runner.run_agent("market", "idea", [])
    assert any("analysis" in w for w in out.warnings)


# ---------------------------------------------------------------- critic

def test_select_review_targets_spreads_across_agents_and_skips_critic():
    claims = [
        Claim(id="market-1", text="Demand is high among rural students", agent="market", kind="fact"),
        Claim(id="market-2", text="Students use phones", agent="market", kind="assumption"),
        Claim(id="finance-1", text="Revenue will reach 5 lakh", agent="finance", kind="estimate"),
        Claim(id="technical-1", text="Use a database", agent="technical", kind="assumption"),
        Claim(id="critic-1", text="Challenge", agent="critic", kind="assumption"),
        Claim(id="finance-p", text="Profit 40000", agent="finance", kind="computed"),
    ]
    ids = [c.id for c in runner.select_review_targets(claims, 3)]
    assert ids[0:2] == ["finance-1", "market-1"] or ids[0:2] == ["market-1", "finance-1"]
    assert "critic-1" not in ids and "finance-p" not in ids
    assert len(ids) == 3 and len(set(ids)) == 3


def _critic_fake(responses):
    """Return one scripted response per call, in order."""
    it = iter(responses)
    def fake(system, user, **kw):
        r = next(it)
        if isinstance(r, Exception):
            raise r
        return r
    return fake


def test_critic_dependency_is_the_reviewed_claim_and_kind_is_forced(monkeypatch):
    prior = _claims(REAL)
    targets = runner.select_review_targets(prior, 3)
    responses = [
        {"weakness": "scalability_risk", "critique": "This only holds if rural connectivity is good enough to reach most districts without an offline mode.",
         "needed_evidence": "Connectivity data for target districts."},
        {"weakness": "NOT_A_TYPE", "critique": "This only holds if pricing can cover content costs, and no revenue source is named yet.",
         "needed_evidence": ""},
        {"weakness": "hidden_assumption", "critique": "This only holds if teachers adopt the tool without training or incentives.",
         "needed_evidence": "A pilot with teachers."},
    ]
    monkeypatch.setattr(runner.client, "call_llm_json", _critic_fake(responses))
    out, raw = runner.run_agent("critic", "idea", prior, max_claims=3)
    assert [c.id for c in out.claims] == ["critic-1", "critic-2", "critic-3"]
    assert [c.depends_on for c in out.claims] == [[t.id] for t in targets]
    assert all(c.kind == "assumption" and c.agent == "critic" for c in out.claims)
    assert len(out.analysis.challenges) == 3 and "(other)" in out.analysis.challenges[1]
    assert len(out.analysis.evidence_gaps) == 2
    assert "Evidence needed:" in out.claims[0].text
    assert len(raw["reviews"]) == 3


def test_critic_rejects_restatements_short_none_and_failed_calls(monkeypatch):
    prior = _claims(REAL)
    t = runner.select_review_targets(prior, 4)
    responses = [
        {"weakness": "missing_evidence", "critique": t[0].text, "needed_evidence": "x"},     # restates target
        {"weakness": "missing_evidence", "critique": "Too vague.", "needed_evidence": ""},   # too short
        {"weakness": "none", "critique": "", "needed_evidence": ""},                          # no weakness
        runner.client.LLMInvalidJSON("bad json"),                                             # model failure
    ]
    monkeypatch.setattr(runner.client, "call_llm_json", _critic_fake(responses))
    out, _ = runner.run_agent("critic", "idea", prior, max_claims=4)
    assert out.claims == [] and out.analysis.challenges == []
    joined = " | ".join(out.warnings)
    for expected in ["restated", "too short", "no weakness", "failed"]:
        assert expected in joined, expected


def test_critic_with_no_claims_makes_no_model_call(monkeypatch):
    def boom(*a, **k):
        raise AssertionError("model must not be called")
    monkeypatch.setattr(runner.client, "call_llm_json", boom)
    out, raw = runner.run_agent("critic", "idea", [])
    assert out.claims == [] and raw == {}


def test_input_validation():
    import pytest
    with pytest.raises(ValueError):
        runner.run_agent("nobody", "idea", [])
    with pytest.raises(ValueError):
        runner.run_agent("market", "   ", [])
    with pytest.raises(ValueError):
        runner.run_agent("market", "idea", [], max_claims=0)


# ------------------------------------- regression tests from your real run

YOUR_RUN = [  # (text, kind the model gave)
    ("The target customers for the AI-powered personalised learning platform are rural Indian students aged 12-18 years old.", "fact"),
    ("Students in rural India face challenges with limited access to quality education and lack of personalized learning resources.", "fact"),
    ("The demand for adaptive learning solutions in rural India is growing due to increasing digital literacy and government initiatives.", "estimate"),
    ("The startup offers a unique AI-powered learning platform tailored for rural Indian students.", "fact"),
    ("The platform provides regional language lessons and adaptive quizzes to cater to diverse educational needs.", "fact"),
    ("The AI-based learning recommendations ensure personalized and efficient learning experiences for students.", "fact"),
    ("The platform tracks student progress and provides actionable insights for educators and parents.", "fact"),
    ("The startup will generate revenue through subscription-based models for regional language lessons and adaptive quizzes.", "fact"),
    ("The platform will require a cloud-based infrastructure to support real-time data processing and AI model training.", "fact"),
]


def test_self_descriptions_are_not_facts():
    kinds = [runner.normalise_kind(t, k) for t, k in YOUR_RUN]
    # market-1..3 describe the outside world and keep their labels
    assert kinds[:3] == ["assumption", "fact", "estimate"]
    # everything that describes the startup itself becomes an assumption
    assert kinds[3:] == ["assumption"] * 6


def test_misplaced_risks_and_uncertainties_are_moved_not_reported_unknown(monkeypatch):
    fake = {
        "claims": [],
        "analysis": {"existing_alternatives": ["Private tutoring"],
                     "risks": ["Free apps may win"], "uncertainties": ["Pricing unknown"],
                     "finance_assumptions": None},
    }
    monkeypatch.setattr(runner.client, "call_llm_json", lambda s, u, **kw: fake)
    out, _ = runner.run_agent("competitor", "idea", [])
    assert out.risks == ["Free apps may win"] and out.uncertainties == ["Pricing unknown"]
    assert out.analysis.existing_alternatives == ["Private tutoring"]
    assert not any("unknown field" in w for w in out.warnings)


def test_unsupported_number_needs_a_number(monkeypatch):
    prior = [Claim(id="finance-1", text="The startup will generate revenue through subscriptions.",
                   agent="finance", kind="assumption")]
    monkeypatch.setattr(runner.client, "call_llm_json", lambda s, u, **kw: {
        "weakness": "unsupported_number",
        "critique": "This only holds if rural families can afford a monthly subscription.",
        "needed_evidence": "A willingness-to-pay survey."})
    out, _ = runner.run_agent("critic", "idea", prior, max_claims=1)
    assert "(missing_evidence)" in out.analysis.challenges[0]


# ---------------------------- competitor: your second real run (claims vs analysis)

REAL_COMPETITOR = {
    "claims": [{"text": t, "kind": "fact", "depends_on": []} for t in [
        "The startup offers AI-powered personalized learning experiences tailored to the specific needs of rural Indian students.",
        "The platform provides regional language lessons, which are critical for students in rural areas where English is not the primary language of instruction.",
        "The AI-based learning recommendations help students improve their learning outcomes by adapting to their individual progress and learning styles.",
        "The platform tracks student progress in real-time, allowing for timely interventions and personalized learning paths."]],
    "analysis": {
        "existing_alternatives": [
            "Government e-learning portals offer basic educational content but lack personalization and regional language support.",
            "Private tutoring platforms provide one-on-one tutoring but are often too expensive and not accessible to rural students.",
            "School-based education systems in rural areas are limited in scope and often lack the technological infrastructure to support personalized learning.",
            "Non-digital alternatives provide basic educational resources but lack the interactive and adaptive features offered by the startup.",
            "Online learning platforms offer comprehensive content but are not specifically tailored for rural Indian students."],
        "competitor_gaps": [
            "Limited personalization and adaptability in existing platforms.",
            "Insufficient regional language support in non-digital alternatives.",
            "Lack of real-time progress tracking and personalized learning recommendations.",
            "High cost and accessibility barriers in private tutoring platforms.",
            "Inadequate infrastructure and digital literacy in rural schools."]},
    "risks": ["Free apps may win"], "uncertainties": ["Pricing unknown"],
}


def test_competitor_claims_are_built_from_analysis_when_model_claims_are_self_descriptions(monkeypatch):
    monkeypatch.setattr(runner.client, "call_llm_json", lambda s, u, **kw: REAL_COMPETITOR)
    out, _ = runner.run_agent("competitor", "idea", [], max_claims=5)
    assert [c.id for c in out.claims] == [f"competitor-{i}" for i in range(1, 6)]
    # alternating: alternative (fact), gap (assumption), alternative, gap, alternative
    assert [c.kind for c in out.claims] == ["fact", "assumption", "fact", "assumption", "fact"]
    assert out.claims[0].text.startswith("Government e-learning portals")
    assert out.claims[1].text.startswith("Limited personalization")
    assert not any(c.text.lower().startswith(runner.SELF_SUBJECTS) for c in out.claims)
    joined = " | ".join(out.warnings)
    assert joined.count("Dropped self-description") == 4 and "built from the analysis" in joined


def test_other_agents_do_not_get_derived_claims_or_self_description_filter(monkeypatch):
    fake = {"claims": [{"text": "The platform will require cloud infrastructure for training.", "kind": "assumption"}],
            "analysis": {"technology_requirements": ["Cloud-based infrastructure for model training"]}}
    monkeypatch.setattr(runner.client, "call_llm_json", lambda s, u, **kw: fake)
    out, _ = runner.run_agent("technical", "idea", [])
    assert [c.id for c in out.claims] == ["technical-1"]


def test_review_prefers_estimates_over_facts_over_assumptions():
    claims = [
        Claim(id="market-1", text="Customers are rural students", agent="market", kind="fact"),
        Claim(id="market-3", text="Demand is expected to grow", agent="market", kind="estimate"),
        Claim(id="market-4", text="The platform can help", agent="market", kind="assumption"),
    ]
    assert runner.select_review_targets(claims, 1)[0].id == "market-3"


def test_circular_evidence_needed_is_flagged(monkeypatch):
    prior = [Claim(id="finance-1", text="Revenue will come from subscriptions", agent="finance", kind="assumption")]
    monkeypatch.setattr(runner.client, "call_llm_json", lambda s, u, **kw: {
        "weakness": "hidden_assumption",
        "critique": "This only holds if the startup can demonstrate a clear revenue model with measurable subscription numbers.",
        "needed_evidence": "The startup must provide evidence of a viable revenue model, including projected subscription numbers."})
    out, _ = runner.run_agent("critic", "idea", prior, max_claims=1)
    assert any("repeats the critique" in w for w in out.warnings)
    assert len(out.claims) == 1          # flagged, not discarded


def test_concrete_evidence_is_not_flagged(monkeypatch):
    prior = [Claim(id="finance-1", text="Revenue will come from subscriptions", agent="finance", kind="assumption")]
    monkeypatch.setattr(runner.client, "call_llm_json", lambda s, u, **kw: {
        "weakness": "hidden_assumption",
        "critique": "This only holds if rural families can afford a monthly subscription fee.",
        "needed_evidence": "A willingness-to-pay survey of 50 households."})
    out, _ = runner.run_agent("critic", "idea", prior, max_claims=1)
    assert not any("repeats the critique" in w for w in out.warnings)


def test_founders_target_customers_are_not_facts():
    text = "The target customers for the AI-powered personalised learning platform are rural Indian students aged 12-18 years old."
    assert runner.normalise_kind(text, "fact") == "assumption"
    # an outside-world statement is untouched
    assert runner.normalise_kind("Students in rural India face limited access to quality education.", "fact") == "fact"

