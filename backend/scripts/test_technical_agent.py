
from app.agents.runner import run_agent


def main():
    idea = """
    An AI-powered personalised learning platform for students
    in rural India. It provides regional language lessons,
    adaptive quizzes, AI-based learning recommendations,
    and student progress tracking.
    """

    print("\nRunning CoFound Technical Agent...\n")

    output, raw = run_agent(
        name="technical",
        idea=idea,
        prior_claims=[],
        max_claims=5
    )

    print("TECHNICAL CLAIMS:")

    for claim in output.claims:
        print(f"\nID: {claim.id}")
        print(f"Claim: {claim.text}")
        print(f"Kind: {claim.kind}")
        print(f"Dependencies: {claim.depends_on}")

    print("\nTECHNOLOGY REQUIREMENTS:")
    for item in output.analysis.technology_requirements:
        print("-", item)

    print("\nTECHNICAL RISKS:")
    for item in output.analysis.technical_risks:
        print("-", item)

    print("\nGENERAL RISKS:")
    for item in output.risks:
        print("-", item)

    print("\nUNCERTAINTIES:")
    for item in output.uncertainties:
        print("-", item)

    print("\nRAW RESPONSE:")
    print(raw)


if __name__ == "__main__":
    main()
