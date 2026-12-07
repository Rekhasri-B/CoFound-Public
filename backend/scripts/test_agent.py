from app.agents.runner import run_agent

def main():
    idea = """
    An AI-powered personalised learning platform
    for students in rural India.

    It provides lessons in regional languages,
    adaptive quizzes and progress tracking.
    """

    print("Running Market Agent...")
    market_output, _ = run_agent(
        name="market",
        idea=idea,
        prior_claims=[],
        max_claims=4
    )

    print("\nRunning Competitor Agent...")
    competitor_output, competitor_raw = run_agent(
        name="competitor",
        idea=idea,
        prior_claims=market_output.claims,
        max_claims=4
    )

    print("\n--- RAW COMPETITOR RESPONSE ---")
    print(competitor_raw)

    print("\n--- MARKET CLAIMS ---")
    for claim in market_output.claims:
        print(f"{claim.id}: {claim.text}")

    print("\n--- COMPETITOR CLAIMS ---")
    for claim in competitor_output.claims:
        print(f"\nID: {claim.id}")
        print(f"Claim: {claim.text}")
        print(f"Depends on: {claim.depends_on}")

    print("\n--- TOTAL CLAIMS ---")
    print(len(market_output.claims) + len(competitor_output.claims))


if __name__ == "__main__":
    main()