
from app.agents.runner import run_agent


def main():

    idea = """
    An AI-powered personalised learning platform for students
    in rural India. It provides regional language lessons,
    adaptive quizzes, AI-based learning recommendations,
    and student progress tracking.
    """

    print("\nRunning CoFound Market Agent...\n")

    output, raw = run_agent(
        name="market",
        idea=idea,
        prior_claims=[],
        max_claims=5
    )

    print("MARKET CLAIMS:")

    for claim in output.claims:
        print(f"\nID: {claim.id}")
        print(f"Claim: {claim.text}")
        print(f"Kind: {claim.kind}")

    print("\nSTRUCTURED MARKET ANALYSIS:")

    print("Target Customers:", output.analysis.target_customers)
    print("Customer Problems:", output.analysis.customer_problems)
    print("Demand Signals:", output.analysis.demand_signals)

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
