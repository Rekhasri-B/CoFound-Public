
from app.llm.client import call_llm_json, usage
from app.config import MODEL_NAME


def main():
    system = """
    You are a startup evaluation assistant.
    Return only a valid JSON object.
    """

    user = """
    Evaluate this startup idea:
    An AI-powered learning platform for rural Indian students.

    Return this JSON structure:
    {
        "idea": "short description",
        "target_users": ["user 1", "user 2"],
        "main_challenge": "one challenge"
    }
    """

    print(f"Testing model: {MODEL_NAME}")

    result = call_llm_json(system, user)

    print("\nLLM Response:")
    print(result)

    print("\nToken Usage:")
    print(usage)


if __name__ == "__main__":
    main()
