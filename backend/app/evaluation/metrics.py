"""Automatic quality measures for agent output (no human labels needed).

Use them to compare two settings (a different model, a changed prompt,
USE_JSON_SCHEMA on or off) on the SAME ideas: run scripts/evaluate_agents.py
before and after, and compare the numbers.
"""

from collections import Counter

from app.agents.runner import (
    DUPLICATE_THRESHOLD, IDEA_COPY_THRESHOLD, max_similarity,
)


def agent_report(output, idea: str) -> dict:
    """Numbers for ONE agent's AgentOutput."""

    texts = [c.text for c in output.claims]
    n = len(texts)
    filled = [k for k, v in output.analysis.model_dump().items() if v]

    return {
        "agent": output.agent,
        "n_claims": n,
        "empty": n == 0,
        "kinds": dict(Counter(c.kind for c in output.claims)),
        # share of claims that are (nearly) the startup idea itself
        "idea_copy_rate": (
            sum(max_similarity(t, [idea]) >= IDEA_COPY_THRESHOLD for t in texts) / n
            if n else None
        ),
        # share of claims the verifier can check (fact / estimate)
        "checkable_rate": (
            sum(c.kind in ("fact", "estimate") for c in output.claims) / n if n else None
        ),
        # share of claims shorter than 6 words (names and fragments, not claims)
        "short_claim_rate": sum(len(t.split()) < 6 for t in texts) / n if n else None,
        "placeholder_leak": sum("specific analytical statement" in t.lower() for t in texts),
        "analysis_fields_filled": len(filled),
        "n_risks": len(output.risks),
        "n_uncertainties": len(output.uncertainties),
        "n_warnings": len(output.warnings),
        "retried": any("asked once more" in w for w in output.warnings),
    }


def cross_agent_duplicates(outputs: list) -> int:
    """How many claims repeat a claim from a DIFFERENT agent."""

    seen: list[tuple[str, str]] = []
    count = 0

    for out in outputs:
        for claim in out.claims:
            others = [t for agent, t in seen if agent != out.agent]
            if others and max_similarity(claim.text, others) >= DUPLICATE_THRESHOLD:
                count += 1
            seen.append((out.agent, claim.text))

    return count


def _avg(values):
    values = [v for v in values if v is not None]
    return sum(values) / len(values) if values else None


def summarise(reports: list[dict]) -> dict:
    """Average over many (idea, agent) reports."""

    n = len(reports)
    if n == 0:
        return {"n_reports": 0}

    copy_rates = [r["idea_copy_rate"] for r in reports if r["idea_copy_rate"] is not None]

    return {
        "n_reports": n,
        "empty_agent_rate": sum(r["empty"] for r in reports) / n,
        "avg_claims": sum(r["n_claims"] for r in reports) / n,
        "avg_idea_copy_rate": sum(copy_rates) / len(copy_rates) if copy_rates else None,
        "avg_checkable_rate": _avg([r["checkable_rate"] for r in reports]),
        "avg_short_claim_rate": _avg([r["short_claim_rate"] for r in reports]),
        "placeholder_leaks": sum(r["placeholder_leak"] for r in reports),
        "avg_warnings": sum(r["n_warnings"] for r in reports) / n,
        "retry_rate": sum(r["retried"] for r in reports) / n,
    }
