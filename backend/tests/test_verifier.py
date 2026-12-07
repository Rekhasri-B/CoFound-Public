import sys
import types

# chromadb is not needed here: tests replace retrieval with fake passages.
try:
    import chromadb  # noqa: F401
except ImportError:
    sys.modules["chromadb"] = types.ModuleType("chromadb")

import pytest

from app.evidence import verifier
from app.schemas import Claim


def make(text="Demand for online learning in rural India is growing.", kind="fact"):
    return Claim(id="market-3", text=text, agent="market", kind=kind)


def hit(text, **meta):
    base = {"text": text, "distance": 0.8, "title": "Report A", "tier": "official",
            "url": "https://example.org/a", "year": 2024}
    return {**base, **meta}


@pytest.fixture
def fake(monkeypatch):
    """Control retrieval and the model's answer."""
    state = {"hits": [], "answer": {}, "retrieve_args": None, "calls": 0}

    def fake_retrieve(query, k=3, max_distance=None):
        state["retrieve_args"] = (query, k, max_distance)
        return state["hits"]

    def fake_llm(system, user, **kw):
        state["calls"] += 1
        a = state["answer"]
        if isinstance(a, Exception):
            raise a
        return a

    monkeypatch.setattr(verifier, "retrieve", fake_retrieve)
    monkeypatch.setattr(verifier.client, "call_llm_json", fake_llm)
    return state


# ------------------------------------------------------------ basic flow

def test_assumptions_and_computed_are_never_checked(fake):
    for kind in ("assumption", "computed"):
        c = verifier.verify_claim(make(kind=kind))
        assert c.status == "not_checked" and c.evidence == []
    assert fake["retrieve_args"] is None and fake["calls"] == 0


def test_no_passages_means_unverified_without_calling_the_model(fake):
    c = verifier.verify_claim(make())
    assert c.status == "unverified" and "No relevant" in c.reason and fake["calls"] == 0


def test_supported_claim_gets_source_attribution(fake):
    fake["hits"] = [hit("Rural digital learning demand has grown strongly since 2020.", url=None),
                    hit("Unrelated text.")]
    fake["answer"] = {"status": "supported", "used_passages": [0], "quote": "Rural digital learning demand has grown strongly since 2020.", "reason": "Passage 0 says demand grew."}
    c = verifier.verify_claim(make())
    assert c.status == "supported"
    ev = c.evidence[0]
    assert ev["title"] == "Report A" and ev["tier"] == "official" and ev["distance"] == 0.8
    assert ev["snippet"].startswith("Rural digital") and ev["passage_index"] == 0
    assert len(c.evidence) == 1          # only the cited passage is attached


def test_missing_metadata_does_not_crash(fake):
    fake["hits"] = [{"text": "Rural online learning demand has grown.", "distance": 0.5}]   # no title/url/tier/year
    fake["answer"] = {"status": "supported", "used_passages": [0], "quote": "Rural online learning demand has grown.", "reason": "ok"}
    c = verifier.verify_claim(make())
    assert c.status == "supported" and c.evidence[0]["title"] == "untitled" and c.evidence[0]["url"] == ""


def test_retrieval_arguments_are_passed(fake):
    verifier.verify_claim(make(), k=5, max_distance=1.1)
    assert fake["retrieve_args"][1:] == (5, 1.1)


# -------------------------------------------------------- safety rules

def test_verdict_without_citation_becomes_unverified(fake):
    fake["hits"] = [hit("Some text.")]
    fake["answer"] = {"status": "supported", "used_passages": [], "reason": "Looks right."}
    c = verifier.verify_claim(make())
    assert c.status == "unverified" and "without citing" in c.reason


@pytest.mark.parametrize("answer", [
    {"status": "definitely", "used_passages": [0], "reason": "x"},   # invalid status
    {"status": "supported", "used_passages": [9, "a", True, {"x": 1}], "reason": "x"},  # junk citations
    {"used_passages": [0]},                                           # missing status
])
def test_bad_model_answers_end_unverified(fake, answer):
    fake["hits"] = [hit("Some text.")]
    fake["answer"] = answer
    assert verifier.verify_claim(make()).status == "unverified"


def test_model_failure_never_becomes_supported_and_does_not_crash(fake):
    fake["hits"] = [hit("Some text.")]
    fake["answer"] = verifier.client.LLMInvalidJSON("bad json")
    c = verifier.verify_claim(make())
    assert c.status == "unverified" and c.reason.startswith("Verifier failed")


def test_contradicted_is_kept_when_cited(fake):
    fake["hits"] = [hit("Rural demand for online learning has fallen sharply.")]
    fake["answer"] = {"status": "contradicted", "used_passages": [0], "quote": "Rural demand for online learning has fallen sharply.", "reason": "Passage says it fell."}
    assert verifier.verify_claim(make()).status == "contradicted"


# ------------------------------------------- invented names and numbers

REAL_COMPETITOR_1 = ("Government e-learning portals like 'Aarogyasathi' and 'Kurukshetra "
                     "Education Portal' offer basic educational content but lack personalization "
                     "and regional language support.")


def test_names_in_quotes_and_numbers_are_extracted():
    assert verifier.specifics_in_claim(REAL_COMPETITOR_1) == ["Aarogyasathi", "Kurukshetra Education Portal"]
    text = "Online platforms like 'BYJU'S' and 'Meritnation' reach 50 million students, 12% of 1,00,000 schools."
    assert verifier.specifics_in_claim(text) == ["BYJU'S", "Meritnation", "50", "12", "100000"]
    assert verifier.specifics_in_claim("Students' needs and parents' goals differ.") == []


def test_invented_names_stop_a_claim_from_being_fully_supported(fake):
    fake["hits"] = [hit("Government portals generally offer basic content without personalization.")]
    fake["answer"] = {"status": "supported", "used_passages": [0], "quote": "Government portals generally offer basic content without personalization.", "reason": "Passage matches."}
    c = verifier.verify_claim(make(REAL_COMPETITOR_1))
    assert c.status == "partially_supported"
    assert "'Aarogyasathi'" in c.reason and "'Kurukshetra Education Portal'" in c.reason


def test_names_present_in_the_passage_keep_supported(fake):
    # The passage now covers the WHOLE claim (it used to stop at "basic content",
    # which never mentioned the "lack personalization ... regional language
    # support" half). This test is about the names, so nothing else may be missing.
    full = ("The Aarogyasathi and Kurukshetra Education Portal offer basic educational "
            "content but lack personalization and regional language support.")
    fake["hits"] = [hit(full)]
    fake["answer"] = {"status": "supported", "used_passages": [0], "quote": full, "reason": "Names appear."}
    assert verifier.verify_claim(make(REAL_COMPETITOR_1)).status == "supported"


def test_numbers_must_appear_in_cited_text(fake):
    claim = "The Indian e-learning market will reach 50 million learners."
    fake["hits"] = [hit("The market has about 30 million learners.")]
    fake["answer"] = {"status": "supported", "used_passages": [0], "quote": "The market has about 30 million learners.", "reason": "Similar topic."}
    assert verifier.verify_claim(make(claim, kind="estimate")).status == "partially_supported"
    fake["hits"] = [hit("Analysts expect 50 million learners.")]
    fake["answer"]["quote"] = "Analysts expect 50 million learners."
    assert verifier.verify_claim(make(claim, kind="estimate")).status == "supported"


def test_thousands_separators_do_not_cause_false_alarms(fake):
    fake["hits"] = [hit("There are 100000 rural schools.")]
    fake["answer"] = {"status": "supported", "used_passages": [0], "quote": "There are 100000 rural schools.", "reason": "ok"}
    c = verifier.verify_claim(make("There are 1,00,000 rural schools.", kind="fact"))
    assert c.status == "supported"


# ---------------------------------------------------------------- batch

def test_one_failure_does_not_stop_the_batch_and_summary_counts(fake):
    fake["hits"] = [hit("Rural online learning demand has grown.")]
    answers = iter([
        verifier.client.LLMInvalidJSON("boom"),
        {"status": "supported", "used_passages": [0], "quote": "Rural online learning demand has grown.", "reason": "ok"},
    ])
    def fake_llm(system, user, **kw):
        a = next(answers)
        if isinstance(a, Exception):
            raise a
        return a
    verifier.client.call_llm_json = fake_llm   # restored by monkeypatch fixture teardown
    claims = [make(), Claim(id="m-2", text="Rural online learning demand is growing.", agent="market", kind="estimate"),
              Claim(id="f-1", text="Revenue will come from subscriptions.", agent="finance", kind="assumption")]
    verifier.verify_claims(claims)
    assert [c.status for c in claims] == ["unverified", "supported", "not_checked"]
    s = verifier.verification_summary(claims)
    assert s["n_checked"] == 2 and s["supported_rate"] == 0.5 and s["unsupported_rate"] == 0.5


# ------------------------------------------ scoring the verifier against a human

def test_score_verifier_known_values():
    from app.evaluation.verifier_scoring import score_verifier
    s = score_verifier([("supported", "supported"), ("supported", "unverified"),
                        ("unverified", "unverified"), ("unverified", "unverified")])
    assert s["n"] == 4 and s["exact_accuracy"] == 0.75 and s["cohen_kappa"] == pytest.approx(0.5)


def test_any_support_accuracy_forgives_hedging():
    from app.evaluation.verifier_scoring import score_verifier
    s = score_verifier([("supported", "partially_supported"), ("unverified", "unverified")])
    assert s["exact_accuracy"] == 0.5 and s["any_support_accuracy"] == 1.0


def test_score_verifier_ignores_bad_labels_and_handles_empty():
    from app.evaluation.verifier_scoring import score_verifier
    assert score_verifier([]) == {"n": 0}
    assert score_verifier([("maybe", "supported")]) == {"n": 0}
    assert score_verifier([("supported", "supported")] * 2)["cohen_kappa"] is None   # one label only


def test_verify_claim_uses_hits_it_is_given(fake):
    fake["hits"] = [hit("WRONG passage that must not be used.")]
    fake["answer"] = {"status": "supported", "used_passages": [0], "quote": "Demand for online learning in rural India is growing fast.", "reason": "ok"}
    given = [hit("Demand for online learning in rural India is growing fast.")]

    c = verifier.verify_claim(make(), hits=given)

    assert fake["retrieve_args"] is None          # no second retrieval
    assert c.status == "supported" and "growing fast" in c.evidence[0]["snippet"]


# ------------------------------------------------------- the quote check
# These reproduce the bad verdicts from the real run (market-2, -3, -5).

REAL_PASSAGES = [
    hit("to sup port and enhance the teaching and learning process. For children, this includes "
        "using digital tools to undertake activities such as practice and doubt resolution, "
        "test prepara tion, attending online classes etc."),
    hit("Government of India has made AI a national priority through the IndiaAI Mission and the "
        "establishment of the AI Center of Excellence for Education. Despite this promise, EdTech "
        "adoption remains uneven. Solutions continue to dispropor tionately serve high- and "
        "middle-income, english-speaking users."),
]

MARKET_2 = "Students in rural India face challenges with limited access to quality education and lack of personalized learning resources."


def test_generic_quote_unrelated_to_claim_is_rejected(fake):
    """market-2: the model said 'partially_supported' using a generic passage."""
    fake["hits"] = REAL_PASSAGES
    fake["answer"] = {"status": "partially_supported", "used_passages": [0],
                      "quote": "For children, this includes using digital tools to undertake activities such as practice and doubt resolution",
                      "reason": "General context of digital education."}
    c = verifier.verify_claim(make(MARKET_2))
    assert c.status == "unverified" and "not about the claim" in c.reason and c.evidence[0].get("quote") is None


def test_missing_quote_is_rejected(fake):
    fake["hits"] = REAL_PASSAGES
    fake["answer"] = {"status": "supported", "used_passages": [0], "reason": "Looks right."}
    c = verifier.verify_claim(make(MARKET_2))
    assert c.status == "unverified" and "no usable supporting quote" in c.reason


def test_invented_quote_is_rejected(fake):
    """The model 'quotes' a sentence that is not in the passages."""
    fake["hits"] = REAL_PASSAGES
    fake["answer"] = {"status": "supported", "used_passages": [1],
                      "quote": "AI in education is expected to increase in rural India as technology adoption rises.",
                      "reason": "Passage says so."}
    c = verifier.verify_claim(make("The use of AI in education is expected to increase in rural India as technology adoption rates rise.", kind="estimate"))
    assert c.status == "unverified" and "word for word" in c.reason


def test_real_quote_survives_pdf_spacing_and_is_saved(fake):
    fake["hits"] = REAL_PASSAGES
    fake["answer"] = {"status": "partially_supported", "used_passages": [1],
                      "quote": "Despite this promise, EdTech adoption remains uneven. Solutions continue to disproportionately serve high- and middle-income, english-speaking users.",
                      "reason": "Adoption is uneven."}
    c = verifier.verify_claim(make("EdTech adoption in India remains uneven and mostly serves middle-income users.", kind="estimate"))
    assert c.status == "partially_supported"
    assert "remains uneven" in c.evidence[0]["quote"]


def test_quote_helpers():
    assert verifier.quote_in_passages("Dispropor tionately, serve", ["... disproportionately serve ..."])
    assert not verifier.quote_in_passages("", ["anything"])
    assert not verifier.quote_is_about_claim("Rural students lack devices.", "The weather was pleasant today.")
def test_quote_is_attached_to_the_correct_cited_passage(fake):
    fake["hits"] = [
        hit("Rural education needs better infrastructure."),
        hit("Demand for online learning in rural India is growing.")
    ]

    fake["answer"] = {
        "status": "supported",
        "used_passages": [0, 1],
        "quote": "Demand for online learning in rural India is growing.",
        "reason": "Passage 1 directly supports the claim."
    }

    c = verifier.verify_claim(make())

    assert c.status == "supported"
    assert len(c.evidence) == 2
    assert "quote" not in c.evidence[0]
    assert c.evidence[1]["quote"] == fake["answer"]["quote"]

