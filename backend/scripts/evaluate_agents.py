"""Run every agent on several DIFFERENT startup ideas and print quality numbers.

    python -m scripts.evaluate_agents            (agents only)
    python -m scripts.evaluate_agents --verify   (also check claims against ChromaDB,
                                                  only for ideas marked has_evidence)

Why several ideas: a prompt tuned on one idea (rural education) can look good and
fail on any other. Run this BEFORE and AFTER a change (new model, new prompt,
USE_JSON_SCHEMA=1) and compare results/agent_eval.json.
"""

import json
import sys

from app.agents.runner import run_agent
from app.config import BASE_DIR, MODEL_NAME, USE_JSON_SCHEMA
from app.evaluation.metrics import agent_report, cross_agent_duplicates, summarise

IDEAS = [
    {
        "name": "rural_education",
        "has_evidence": True,       # your ChromaDB documents are about education
        "text": "An AI-powered personalised learning platform for students in rural "
                "India. It provides regional language lessons, adaptive quizzes, "
                "AI-based learning recommendations, and student progress tracking.",
    },
    {
        "name": "farm_to_restaurant",
        "has_evidence": False,
        "text": "A mobile app that lets small vegetable farmers in Tamil Nadu sell "
                "directly to restaurants and hotels, without middlemen, with daily "
                "price updates and scheduled pickups.",
    },
    {
        "name": "clinic_assistant",
        "has_evidence": False,
        "text": "A WhatsApp-based assistant for small clinics in India that books "
                "appointments, sends reminders to patients and reduces missed visits.",
    },
    {
        "name": "used_phones",
        "has_evidence": False,
        "text": "A service that repairs and resells used smartphones to college "
                "students in India at half the price of new phones, with a 6-month warranty.",
    },
]

SPECIALISTS = ["market", "competitor", "finance", "technical"]


def main():
    verify = "--verify" in sys.argv
    all_reports, per_idea = [], {}

    for idea in IDEAS:
        print(f"\n=== {idea['name']} ===")
        outputs, claims = [], []

        for name in SPECIALISTS:
            out, _ = run_agent(name, idea["text"], claims, max_claims=5)
            outputs.append(out)
            claims.extend(out.claims)

        critic, _ = run_agent("critic", idea["text"], claims, max_claims=4)
        outputs.append(critic)
        claims.extend(critic.claims)

        reports = [agent_report(o, idea["text"]) for o in outputs]
        all_reports.extend(reports)

        for r in reports:
            print(f"  {r['agent']:11} claims={r['n_claims']} kinds={r['kinds']} "
                  f"idea_copy={r['idea_copy_rate']} checkable={r['checkable_rate']} "
                  f"short={r['short_claim_rate']} warnings={r['n_warnings']}"
                  f"{'  RETRIED' if r['retried'] else ''}{'  EMPTY' if r['empty'] else ''}")

        dup = cross_agent_duplicates(outputs)
        print(f"  claims repeated across agents: {dup}")
        per_idea[idea["name"]] = {"reports": reports, "cross_agent_duplicates": dup}

        if verify and idea["has_evidence"]:
            from app.evidence.verifier import verify_claims, verification_summary
            verify_claims(claims)
            summary = verification_summary(claims)
            print("  verification:", summary)
            per_idea[idea["name"]]["verification"] = summary

    summary = summarise(all_reports)
    print("\nOVERALL:", summary)

    out_dir = BASE_DIR / "results"
    out_dir.mkdir(exist_ok=True)
    path = out_dir / "agent_eval.json"
    path.write_text(json.dumps(
        {"model": MODEL_NAME, "json_schema": USE_JSON_SCHEMA,
         "overall": summary, "per_idea": per_idea}, indent=2), encoding="utf-8")
    print("Saved:", path)


if __name__ == "__main__":
    main()
