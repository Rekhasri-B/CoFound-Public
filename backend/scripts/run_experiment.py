import json

from app.agents.runner import run_agent
from app.config import BASE_DIR

IDEA = """
An AI-powered personalised learning platform for students
in rural India. It provides regional language lessons,
adaptive quizzes, AI-based learning recommendations,
and student progress tracking.
"""

SPECIALISTS = ["market", "competitor", "finance", "technical"]


def show(output):
    for claim in output.claims:
        print(f"\nID: {claim.id}\nClaim: {claim.text}\nKind: {claim.kind}"
              f"\nDependencies: {claim.depends_on}")
    print("\nANALYSIS:", output.analysis.model_dump(exclude_defaults=True))
    if output.warnings:
        print("\nWARNINGS (things the runner dropped or repaired):")
        for w in output.warnings:
            print(" -", w)


def main():
    all_claims = []
    run_report = {}      # warnings per agent, saved so an empty agent can be explained

    # 1) Specialists work independently (they do not see each other's claims).
    for name in SPECIALISTS:
        print(f"\n=== {name.upper()} ===")
        output, _ = run_agent(name, IDEA, all_claims, max_claims=5)
        all_claims.extend(output.claims)
        show(output)
        run_report[name] = {"n_claims": len(output.claims), "warnings": output.warnings}
        if not output.claims:
            print(f"\n!! {name} produced NO claims - read its warnings above.")

    # 2) The critic reviews ALL claims (not just the last 10), one at a time.
    print("\n=== CRITIC ===")
    output, _ = run_agent("critic", IDEA, all_claims, max_claims=4)
    all_claims.extend(output.claims)
    show(output)
    run_report["critic"] = {"n_claims": len(output.claims), "warnings": output.warnings}
    print("\nCHALLENGES:", *output.analysis.challenges, sep="\n - ")
    print("\nEVIDENCE GAPS:", *output.analysis.evidence_gaps, sep="\n - ")

    print(f"\nTotal claims: {len(all_claims)}")

    # Save the claims so run_verification.py can reuse them without
    # running the (slow) agents again.
    out_dir = BASE_DIR / "results"
    out_dir.mkdir(exist_ok=True)
    (out_dir / "last_claims.json").write_text(
        json.dumps([c.model_dump() for c in all_claims], indent=2),
        encoding="utf-8",
    )
    print("Saved:", out_dir / "last_claims.json")
    (out_dir / "last_run_report.json").write_text(
        json.dumps(run_report, indent=2), encoding="utf-8"
    )
    print("Saved:", out_dir / "last_run_report.json")


if __name__ == "__main__":
    main()


