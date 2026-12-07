
from app.agents.runner import run_agent


def main():
    idea = """
    An AI-powered personalised learning platform for students
    in rural India. It provides regional language lessons,
    adaptive quizzes, AI-based learning recommendations,
    and student progress tracking.
    """

    all_claims = []

    agent_order = [
        "market",
        "competitor",
        "finance",
        "technical"
    ]

    for agent_name in agent_order:
        print(f"\nRunning {agent_name.upper()} Agent...\n")

        output, raw = run_agent(
            name=agent_name,
            idea=idea,
            prior_claims=all_claims,
            max_claims=5
        )

        all_claims.extend(output.claims)

    print("\nRunning CRITIC Agent...\n")

    output, raw = run_agent(
        name="critic",
        idea=idea,
        prior_claims=all_claims,
        max_claims=3
    )

    print("CRITIC CLAIMS:")

    for claim in output.claims:
        print(f"\nID: {claim.id}")
        print(f"Claim: {claim.text}")
        print(f"Kind: {claim.kind}")
        print(f"Dependencies: {claim.depends_on}")

    print("\nCHALLENGES:")
    for challenge in output.analysis.challenges:
        print("-", challenge)

    print("\nEVIDENCE GAPS:")
    for gap in output.analysis.evidence_gaps:
        print("-", gap)

    print("\nRISKS:")
    for risk in output.risks:
        print("-", risk)

    print("\nUNCERTAINTIES:")
    for uncertainty in output.uncertainties:
        print("-", uncertainty)

    print("\nTOTAL PREVIOUS CLAIMS:", len(all_claims))
    for claim in all_claims:
            print(f"\nID: {claim.id}")
            print(f"Agent: {claim.agent}")
            print(f"Claim: {claim.text}")



if __name__ == "__main__":
    main()
