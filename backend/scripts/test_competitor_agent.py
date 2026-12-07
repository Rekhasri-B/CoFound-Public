
from app.agents.runner import run_agent


def main():

    idea = """
    An AI-powered personalised learning platform for students
    in rural India. It provides regional language lessons,
    adaptive quizzes, AI-based learning recommendations,
    and student progress tracking.
    """

    print("\nRunning CoFound Competitor Agent...\n")

    output, raw = run_agent(
        name="competitor",
        idea=idea,
        prior_claims=[],
        max_claims=5
    )

    print("COMPETITOR CLAIMS:")

    for claim in output.claims:
        print(f"\nID: {claim.id}")
        print(f"Claim: {claim.text}")
        print(f"Kind: {claim.kind}")
        print(f"Dependencies: {claim.depends_on}")

    print("\nSTRUCTURED COMPETITOR ANALYSIS:")

    print("Existing Alternatives:", output.analysis.existing_alternatives)
    print("Competitor Gaps:", output.analysis.competitor_gaps)

    print("\nRISKS:")
    for risk in output.risks:
        print("-", risk)

    print("\nUNCERTAINTIES:")
    for uncertainty in output.uncertainties:
        print("-", uncertainty)

    print("\nRAW RESPONSE:")
    print(raw)


if __name__ == "__main__":
    main()
