import re

from pydantic import ValidationError
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from app.config import MODEL_NAME, USE_JSON_SCHEMA
from app.llm import client
from app.agents.prompts import COMMON_RULES, ROLES
from app.schemas import (
    Claim,
    AgentOutput,
    AgentAnalysis,
    Assumptions
)


LLM_KINDS = {"fact", "estimate", "assumption"}

PLACEHOLDERS = {
    "a specific analytical statement",
    "", "...", "…", "n/a", "none", "null",
    "placeholder", "unknown"
}

# Two claims whose word-overlap similarity (0 to 1) is at or above this
# are treated as the same statement. 0.45 was chosen from your own log
# (copies scored 0.53-1.00, the next most similar pair 0.34). Word overlap is simple:
# it catches copies and light rewording, not deep paraphrases.
DUPLICATE_THRESHOLD = 0.45

MIN_CRITIQUE_CHARS = 25

# The critic prompt requires this opening. A critique that starts any other
# way (your log: "The claim that the startup idea is supported by...") was
# empty talk, so it is rejected.
REQUIRED_CRITIQUE_START = "this only holds if"

# A claim this similar to the startup idea itself is a copy of the idea, not
# new analysis. 0.5 keeps only near-copies (your market-2 scored 0.70; every
# genuinely different claim in your logs scored 0.33 or less).
IDEA_COPY_THRESHOLD = 0.5

# An agent with fewer usable claims than this is asked once more.
MIN_CLAIMS = 2

# A plain-text "claim" (not a JSON object) is rescued only if it looks like a
# real sentence.
MIN_STRING_CLAIM_CHARS = 25

# If an agent ends with NO claims, build them from its analysis lists (all
# "assumption": nothing here is verified).
DERIVE_WHEN_EMPTY = {
    "market": ["target_customers", "customer_problems", "demand_signals"],
    "finance": ["revenue_model", "pricing_strategy", "cost_drivers"],
    "technical": ["technology_requirements", "technical_risks"],
}

RETRY_NOTE = (
    "\n\nYOUR PREVIOUS ANSWER WAS REJECTED: it had too few usable claims. "
    "Claims must be JSON objects, must add new information, and must not "
    "repeat the startup idea or list its features. "
    "Answer again in the same JSON format with at least 2 new claims."
)

# Analysis fields per agent. Only used to build the optional JSON schema.
ROLE_ANALYSIS_FIELDS = {
    "market": ["target_customers", "customer_problems", "demand_signals"],
    "competitor": ["existing_alternatives", "competitor_gaps"],
    "finance": ["revenue_model", "pricing_strategy", "cost_drivers"],
    "technical": ["technology_requirements", "technical_risks"],
    "single": [
        "target_customers", "customer_problems", "demand_signals",
        "existing_alternatives", "competitor_gaps", "revenue_model",
        "pricing_strategy", "cost_drivers", "technology_requirements",
        "technical_risks",
    ],
}

# A claim that starts like this describes what the startup itself does or
# will do. That is a plan or an assumption, not a fact about the outside
# world, so it must not be labelled "fact" or "estimate" (and later sent to
# the evidence verifier as if a source could confirm it).
SELF_SUBJECTS = (
    "the startup", "the platform", "the system", "the app", "the product",
    "the solution", "the ai ", "the ai-", "the model", "our ",
)

# Agents whose claims must be about the OUTSIDE world (other products, the
# market). In your run the competitor agent wrote only self-descriptions in
# "claims" but gave a good list in "analysis.existing_alternatives".
# For these agents: self-descriptions are dropped, and claims are built from
# the analysis lists instead: (analysis field, claim kind).
EXTERNAL_ONLY_AGENTS = {"competitor"}
ANALYSIS_DERIVED_CLAIMS = {
    "competitor": [("existing_alternatives", "fact"),
                   ("competitor_gaps", "assumption")],
}
MIN_DERIVED_CHARS = 20

# A claim built from an analysis list must be a sentence, not a name. Your log:
# the 3-word item "Private tutoring services" became a "fact", was sent to the
# verifier and then picked for review by the critic.
MIN_DERIVED_WORDS = 6

# A "claim" shorter than this is a name or a fragment, not a statement.
MIN_CLAIM_WORDS = 4

# The model sometimes writes the banned placeholder after a colon.
_PLACEHOLDER_TAIL = re.compile(
    r"\s*[:\-\u2013\u2014]\s*a specific analytical statement\.?\s*$", re.IGNORECASE
)

# Agents whose statements about the OUTSIDE world can be checked against your
# documents. If the model calls such a statement an "assumption" it is promoted
# to "fact" (so the verifier sees it), unless it is a guess, a plan or about
# the startup itself.
PROMOTE_AGENTS = {"market", "competitor"}
HEDGE_WORDS = (
    " may ", " might ", " could ", " would ", " should ", " will ", " likely",
    " expected to", " aims to", " plans to", " potential", " possibly", " probably",
)
_SELF_MENTION = re.compile(
    r"\b(the|our) (startup|platform|app|product|system|solution)\b|\bour\b|\bwe\b"
)

# If "evidence needed" is at least this similar to the critique itself, it
# is probably just the critique repeated. Measured on your log: circular
# ones scored 0.33-0.51, a concrete test scored 0.00.
NEEDED_REPEATS_CRITIQUE = 0.3

# Phrases that mark the founder's own choice of customers, not an outside fact.
SELF_PHRASES = ("target customers", "target audience")

# Models sometimes nest these inside "analysis" instead of at the top level.
MISPLACED_FIELDS = ("risks", "uncertainties", "finance_assumptions")

WEAKNESS_TYPES = {
    "unsupported_number", "unsupported_certainty", "hidden_assumption",
    "missing_evidence", "scalability_risk", "dependency_risk",
    "unrealistic_estimate",
}

# Words that often signal an over-confident statement. Used only to decide
# WHICH claims the critic reviews first (a simple heuristic, not a proof).
CERTAINTY_WORDS = (
    "will ", "primary", "significant", "high demand", "proven",
    "guarantee", "always", "major", "robust", "growing", "large",
)


# ---------------------------------------------------------------- helpers

def max_similarity(text: str, existing: list[str]) -> float:
    """Highest word-overlap similarity (0 to 1) between text and any item."""

    if not existing:
        return 0.0

    try:
        matrix = TfidfVectorizer(stop_words="english").fit_transform(
            existing + [text]
        )
    except ValueError:      # nothing left after removing common words
        return 0.0

    return float(cosine_similarity(matrix[-1], matrix[:-1]).max())


def is_duplicate(text: str, existing: list[str]) -> bool:
    """True if `text` is nearly the same as something already said."""

    return max_similarity(text, existing) >= DUPLICATE_THRESHOLD


def _dict_to_text(item: dict) -> str:
    """Models sometimes return {"name": "...", "explanation": "..."}
    where a plain string was requested. Turn it into one string."""

    if isinstance(item.get("text"), str):
        return item["text"].strip()

    parts = [v.strip() for v in item.values() if isinstance(v, str) and v.strip()]

    # Drop a part that already appears (ignoring case) inside a longer part.
    # Your log had "School Teachers - school teachers - School teachers
    # provide ..." because the model repeated the name in every field.
    kept = []
    for i, part in enumerate(parts):
        low = part.lower()
        redundant = any(
            j != i and low in other.lower()
            and (len(other) > len(part) or (len(other) == len(part) and j < i))
            for j, other in enumerate(parts)
        )
        if not redundant:
            kept.append(part)

    return " - ".join(kept)


def _clean_string_list(value, warnings: list[str] | None = None, label: str = "") -> list[str]:
    """Return only meaningful strings from a list. Repairs dict items and
    reports anything it has to drop."""

    if not isinstance(value, list):
        return []

    cleaned = []

    for item in value:

        if isinstance(item, dict):
            item = _dict_to_text(item)
            if warnings is not None:
                warnings.append(f"{label}: converted an object item into text.")

        if isinstance(item, str):
            item = item.strip()
            if item.lower() not in PLACEHOLDERS:
                cleaned.append(item)
        elif warnings is not None:
            warnings.append(f"{label}: dropped an item of type {type(item).__name__}.")

    return cleaned


def normalise_kind(text: str, kind: str) -> str:
    """Self-descriptions are assumptions, whatever label the model chose."""

    lowered = text.lower()

    if kind in ("fact", "estimate") and (
        lowered.startswith(SELF_SUBJECTS)
        or any(phrase in lowered for phrase in SELF_PHRASES)
    ):
        return "assumption"

    return kind


def promote_kind(agent: str, text: str, kind: str) -> str:
    """'assumption' -> 'fact' for market/competitor statements about the outside
    world that contain no hedge and do not mention the startup."""

    if agent not in PROMOTE_AGENTS or kind != "assumption":
        return kind

    lowered = f" {text.lower().strip()} "

    if lowered.strip().startswith(SELF_SUBJECTS) or _SELF_MENTION.search(lowered):
        return kind

    if any(word in lowered for word in HEDGE_WORDS):
        return kind

    return "fact"


def _lift_misplaced_fields(raw: dict, warnings: list[str]) -> dict:
    """Move risks / uncertainties / finance_assumptions out of "analysis"
    (where small models often put them) up to the top level."""

    analysis = raw.get("analysis")

    if not isinstance(analysis, dict):
        return raw

    raw, analysis = dict(raw), dict(analysis)

    for key in MISPLACED_FIELDS:
        if key in analysis:
            value = analysis.pop(key)
            if value and not raw.get(key):
                raw[key] = value
                warnings.append(f"Moved '{key}' from analysis to the top level.")

    raw["analysis"] = analysis

    return raw


def _validate_analysis(raw: dict, warnings: list[str]) -> AgentAnalysis:
    """Validate the structured analysis returned by an agent."""

    data = raw.get("analysis")

    if not isinstance(data, dict):
        warnings.append("analysis: missing or not an object.")
        return AgentAnalysis()

    known = set(AgentAnalysis.model_fields)
    cleaned = {}

    for field_name, value in data.items():

        if field_name not in known:
            warnings.append(f"analysis: unknown field '{field_name}' ignored.")
            continue

        if isinstance(value, str):
            value = [value]

        if isinstance(value, list):
            cleaned[field_name] = _clean_string_list(
                value, warnings, f"analysis.{field_name}"
            )
        else:
            warnings.append(f"analysis.{field_name}: expected a list.")

    try:
        return AgentAnalysis(**cleaned)
    except ValidationError:
        warnings.append("analysis: failed schema validation.")
        return AgentAnalysis()


def _validate_finance_assumptions(raw: dict):
    """Validate financial assumptions if supplied."""

    data = raw.get("finance_assumptions")

    if not isinstance(data, dict):
        return None

    try:
        return Assumptions(**data)
    except (ValidationError, TypeError, ValueError):
        return None


# ------------------------------------------------------------- main entry

def run_agent(
    name: str,
    idea: str,
    prior_claims: list[Claim],
    max_claims: int = 6
):
    """Run one agent and return (AgentOutput, raw_json).

    Specialist agents (market, competitor, finance, technical, single)
    work independently and do NOT see earlier claims. In your logs they
    copied earlier claims when they could see them.
    The critic is different: it reviews existing claims one at a time.
    """

    if name not in ROLES:
        raise ValueError(f"Unknown agent: {name}")

    if not isinstance(idea, str) or not idea.strip():
        raise ValueError("Startup idea cannot be empty.")

    if max_claims < 1:
        raise ValueError("max_claims must be at least 1")

    if name == "critic":
        return _run_critic(idea, prior_claims, max_claims)

    return _run_specialist(name, idea, prior_claims, max_claims)


def _strings_schema(min_items: int = 0, max_items: int | None = None) -> dict:
    schema = {"type": "array", "items": {"type": "string"}}
    if min_items:
        schema["minItems"] = min_items
    if max_items:
        schema["maxItems"] = max_items
    return schema


def _schema_for(name: str, max_claims: int = 5) -> dict | None:
    """JSON schema for Ollama structured output, or None when it is off.

    With a schema the model cannot return claims as plain strings or invent
    field names. Off by default (USE_JSON_SCHEMA in .env) and never used with
    qwen3, whose thinking mode can ignore it.
    """

    if not USE_JSON_SCHEMA or "qwen3" in MODEL_NAME.lower():
        return None

    fields = ROLE_ANALYSIS_FIELDS.get(name)

    if not fields:
        return None

    return {
        "type": "object",
        "properties": {
            "claims": {
                "type": "array",
                "minItems": 1,
                "maxItems": max_claims,
                "items": {
                    "type": "object",
                    "properties": {
                        "text": {"type": "string"},
                        "kind": {"type": "string", "enum": sorted(LLM_KINDS)},
                        "depends_on": _strings_schema(),
                    },
                    "required": ["text", "kind"],
                },
            },
            "analysis": {
                "type": "object",
                "properties": {f: _strings_schema(1, 5) for f in fields},
                "required": list(fields),
            },
            "risks": _strings_schema(),
            "uncertainties": _strings_schema(),
        },
        "required": ["claims", "analysis", "risks", "uncertainties"],
    }


def _critic_schema() -> dict | None:
    if not USE_JSON_SCHEMA or "qwen3" in MODEL_NAME.lower():
        return None

    return {
        "type": "object",
        "properties": {
            "weakness": {"type": "string", "enum": sorted(WEAKNESS_TYPES) + ["none"]},
            "critique": {"type": "string"},
            "needed_evidence": {"type": "string"},
        },
        "required": ["weakness", "critique", "needed_evidence"],
    }


def _is_idea_copy(text: str, idea: str) -> bool:
    """True if a claim is (nearly) the startup idea itself."""

    return bool(idea) and max_similarity(text, [idea]) >= IDEA_COPY_THRESHOLD


def _collect_claims(name, raw, idea, claims, seen_texts, max_claims, warnings):
    """Check the model's "claims" list and append the good ones to `claims`."""

    items = raw.get("claims")

    if not isinstance(items, list):
        warnings.append("claims: missing or not a list.")
        return

    for item in items:

        if len(claims) >= max_claims:
            break

        # Small models often return plain strings. Keep a string that is a
        # real sentence (as an assumption) instead of losing the whole claim.
        if isinstance(item, str):
            plain = item.strip()
            if len(plain) >= MIN_STRING_CLAIM_CHARS and len(plain.split()) >= 4:
                warnings.append(
                    "claims: converted a plain-text claim into an object "
                    "(kind set to 'assumption')."
                )
                item = {"text": plain, "kind": "assumption"}

        if not isinstance(item, dict):
            warnings.append("claims: dropped an item that was not an object.")
            continue

        claim_text = item.get("text")

        if not isinstance(claim_text, str):
            continue

        claim_text = _PLACEHOLDER_TAIL.sub("", claim_text.strip()).strip()

        if claim_text.lower() in PLACEHOLDERS:
            continue

        if len(claim_text.split()) < MIN_CLAIM_WORDS:
            warnings.append(f"Dropped a fragment that is too short to be a claim: {claim_text!r}")
            continue

        if name in EXTERNAL_ONLY_AGENTS and claim_text.lower().startswith(SELF_SUBJECTS):
            warnings.append(f"Dropped self-description: {claim_text[:80]!r}")
            continue

        if _is_idea_copy(claim_text, idea):
            warnings.append(f"Dropped a claim that repeats the startup idea: {claim_text[:80]!r}")
            continue

        if is_duplicate(claim_text, seen_texts):
            warnings.append(f"Dropped duplicate claim: {claim_text[:80]!r}")
            continue

        seen_texts.append(claim_text)

        # The agent did not see any claim IDs, so any ID it gives is invented.
        deps = item.get("depends_on")
        if isinstance(deps, list) and deps:
            warnings.append(
                f"{name}-{len(claims) + 1}: rejected invented dependencies {deps}."
            )

        kind = item.get("kind")

        if kind not in LLM_KINDS:
            warnings.append(
                f"{name}-{len(claims) + 1}: invalid kind {kind!r}, set to 'assumption'."
            )
            kind = "assumption"

        fixed_kind = normalise_kind(claim_text, kind)

        if fixed_kind != kind:
            warnings.append(
                f"{name}-{len(claims) + 1}: describes the startup itself, "
                f"so '{kind}' was changed to '{fixed_kind}'."
            )
            kind = fixed_kind

        if item.get("kind") == "assumption":
            promoted = promote_kind(name, claim_text, kind)
            if promoted != kind:
                warnings.append(
                    f"{name}-{len(claims) + 1}: states something about the outside "
                    f"world, so '{kind}' was changed to '{promoted}' so that it can "
                    "be checked against your documents."
                )
                kind = promoted

        claims.append(
            Claim(
                id=f"{name}-{len(claims) + 1}",
                text=claim_text,
                agent=name,
                kind=kind,
                depends_on=[]
            )
        )


def _run_specialist(name, idea, prior_claims, max_claims):

    # MAX_CLAIMS may appear in the role prompt as well as in the common rules.
    system = (ROLES[name] + "\n\n" + COMMON_RULES).replace("MAX_CLAIMS", str(max_claims))
    user = f"STARTUP IDEA:\n{idea}\n\nCLAIMS SO FAR:\nNone yet."

    schema = _schema_for(name, max_claims)
    extra = {"schema": schema} if schema else {}

    raw = client.call_llm_json(system, user, **extra)

    warnings: list[str] = []
    raw = _lift_misplaced_fields(raw, warnings)

    # Texts that new claims must not repeat (earlier agents + this agent).
    seen_texts = [claim.text for claim in prior_claims]
    claims: list[Claim] = []

    _collect_claims(name, raw, idea, claims, seen_texts, max_claims, warnings)

    analysis = _validate_analysis(raw, warnings)

    _add_claims_from_analysis(name, analysis, claims, seen_texts, max_claims, warnings, idea)

    # Second chance: too few usable claims (your last run: finance had none,
    # market had only restatements of the idea).
    retry_raw = None

    if len(claims) < min(MIN_CLAIMS, max_claims):
        warnings.append(
            f"Only {len(claims)} usable claim(s); the model was asked once more."
        )

        try:
            retry_raw = client.call_llm_json(system, user + RETRY_NOTE, **extra)
        except (client.LLMError, ValueError) as exc:
            warnings.append(f"Second attempt failed: {exc}")
        else:
            retry_raw = _lift_misplaced_fields(retry_raw, warnings)
            _collect_claims(name, retry_raw, idea, claims, seen_texts, max_claims, warnings)

            if not any(getattr(analysis, f) for f in AgentAnalysis.model_fields):
                analysis = _validate_analysis(retry_raw, warnings)

            _add_claims_from_analysis(
                name, analysis, claims, seen_texts, max_claims, warnings, idea
            )

    # Last resort: still nothing, so use the agent's own analysis lists.
    if not claims and name in DERIVE_WHEN_EMPTY:
        _add_claims_from_analysis(
            name, analysis, claims, seen_texts, max_claims, warnings, idea,
            fields=[(field, "assumption") for field in DERIVE_WHEN_EMPTY[name]],
            min_words=1,          # last resort: short phrases are better than nothing
        )

    finance_assumptions = None

    if name == "finance":
        finance_assumptions = _validate_finance_assumptions(raw)

    output = AgentOutput(
        agent=name,
        claims=claims,
        analysis=analysis,
        risks=_clean_string_list(raw.get("risks"), warnings, "risks"),
        uncertainties=_clean_string_list(
            raw.get("uncertainties"), warnings, "uncertainties"
        ),
        finance_assumptions=finance_assumptions,
        warnings=warnings
    )

    if retry_raw is not None:
        raw = {**raw, "retry_response": retry_raw}

    return output, raw


def _add_claims_from_analysis(
    name, analysis, claims, seen_texts, max_claims, warnings, idea="", fields=None,
    min_words=MIN_DERIVED_WORDS,
):
    """Fill remaining claim slots from the agent's own analysis lists,
    taking one item from each field in turn (so both fields are represented)."""

    fields = fields or ANALYSIS_DERIVED_CLAIMS.get(name)

    if not fields or len(claims) >= max_claims:
        return

    queues = [
        (kind, list(getattr(analysis, field_name)))
        for field_name, kind in fields
    ]
    added = 0

    while len(claims) < max_claims and any(items for _, items in queues):
        for kind, items in queues:
            while items:
                text = items.pop(0).strip()
                # Same rule as for the model's own claims: a competitor claim
                # must not be about the startup ("The startup's platform lacks ...").
                if name in EXTERNAL_ONLY_AGENTS and text.lower().startswith(SELF_SUBJECTS):
                    warnings.append(f"Dropped self-description: {text[:80]!r}")
                    continue
                if (
                    len(text) < MIN_DERIVED_CHARS
                    or len(text.split()) < min_words
                    or is_duplicate(text, seen_texts)
                    or _is_idea_copy(text, idea)
                ):
                    continue
                claims.append(Claim(
                    id=f"{name}-{len(claims) + 1}", text=text, agent=name,
                    kind=kind, depends_on=[]
                ))
                seen_texts.append(text)
                added += 1
                break
            if len(claims) >= max_claims:
                break

    if added:
        warnings.append(f"Added {added} claim(s) built from the analysis lists.")


# ----------------------------------------------------------------- critic

def _review_score(claim: Claim) -> int:
    """Higher score = more worth reviewing."""

    score = 0
    lowered = claim.text.lower()

    if claim.kind == "estimate":
        score += 3          # numbers/forecasts are the easiest to get wrong
    elif claim.kind == "fact":
        score += 2
    if any(word in lowered for word in CERTAINTY_WORDS):
        score += 1
    if any(ch.isdigit() for ch in claim.text):
        score += 1

    return score


def select_review_targets(claims: list[Claim], k: int) -> list[Claim]:
    """Choose up to k claims for the critic: the most review-worthy claim
    of each agent first, so the critique is spread across the analysis."""

    candidates = [
        c for c in claims
        if c.agent != "critic" and c.kind != "computed"
    ]

    best_per_agent: dict[str, Claim] = {}

    for claim in candidates:
        current = best_per_agent.get(claim.agent)
        if current is None or _review_score(claim) > _review_score(current):
            best_per_agent[claim.agent] = claim

    chosen = sorted(best_per_agent.values(), key=_review_score, reverse=True)[:k]

    if len(chosen) < k:
        rest = sorted(candidates, key=_review_score, reverse=True)
        chosen += [c for c in rest if c not in chosen][: k - len(chosen)]

    return chosen


def _run_critic(idea: str, prior_claims: list[Claim], max_claims: int):
    """Review up to max_claims claims, ONE model call per claim.

    Why: a 1-2B model asked to review 20 claims in one call copies them.
    Asked about a single claim, the task is small and the dependency
    is known by construction (the claim being reviewed).
    """

    warnings: list[str] = []
    targets = select_review_targets(prior_claims, max_claims)

    if not targets:
        warnings.append("No claims available to review.")
        return AgentOutput(agent="critic", claims=[], warnings=warnings), {}

    existing = [claim.text for claim in prior_claims]
    claims, challenges, gaps, reviews = [], [], [], []

    for target in targets:

        user = (
            f"STARTUP IDEA:\n{idea}\n\n"
            f"CLAIM TO REVIEW [{target.id}] ({target.agent}, {target.kind}):\n"
            f"{target.text}"
        )

        schema = _critic_schema()
        extra = {"schema": schema} if schema else {}

        try:
            raw = client.call_llm_json(
                ROLES["critic"], user, retries=1, num_predict=300, **extra
            )
        except (client.LLMError, ValueError) as exc:
            warnings.append(f"Review of {target.id} failed: {exc}")
            continue

        reviews.append({"target": target.id, "response": raw})

        weakness = str(raw.get("weakness", "")).strip().lower()

        if weakness == "none":
            warnings.append(f"{target.id}: critic reported no weakness.")
            continue

        if weakness not in WEAKNESS_TYPES:
            weakness = "other"

        # "unsupported_number" only makes sense if the claim contains a number.
        if weakness == "unsupported_number" and not any(ch.isdigit() for ch in target.text):
            weakness = "missing_evidence"

        critique = raw.get("critique")
        needed = raw.get("needed_evidence")

        if (
            not isinstance(critique, str)
            or len(critique.strip()) < MIN_CRITIQUE_CHARS
            or critique.strip().lower() in PLACEHOLDERS
        ):
            warnings.append(f"{target.id}: critique missing or too short.")
            continue

        critique = critique.strip()

        # Reject a critique that just repeats the target or any other claim.
        if is_duplicate(critique, existing):
            warnings.append(f"{target.id}: critique restated an existing claim.")
            continue

        # The prompt requires "This only holds if ...". Anything else in your
        # log was meaningless ("The claim does not explicitly state ...").
        if not critique.lower().lstrip(" \"'\u201c").startswith(REQUIRED_CRITIQUE_START):
            warnings.append(
                f"{target.id}: critique does not start with 'This only holds if' "
                "(the required form), so it was dropped."
            )
            continue

        text = critique

        if isinstance(needed, str) and needed.strip().lower() not in PLACEHOLDERS:
            if max_similarity(needed, [critique]) >= NEEDED_REPEATS_CRITIQUE:
                warnings.append(
                    f"{target.id}: 'evidence needed' mostly repeats the critique "
                    "(it should name a concrete test or data source)."
                )
            text += f" Evidence needed: {needed.strip()}"
            gaps.append(f"[{target.id}] {needed.strip()}")

        existing.append(critique)
        challenges.append(f"[{target.id}] ({weakness}) {critique}")

        claims.append(
            Claim(
                id=f"critic-{len(claims) + 1}",
                text=text,
                agent="critic",
                kind="assumption",          # a critique is never a verified fact
                depends_on=[target.id]      # exactly the claim that was reviewed
            )
        )

    output = AgentOutput(
        agent="critic",
        claims=claims,
        analysis=AgentAnalysis(challenges=challenges, evidence_gaps=gaps),
        warnings=warnings
    )

    return output, {"reviews": reviews}

