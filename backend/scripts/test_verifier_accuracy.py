from app.schemas import Claim
from app.evidence.verifier import verify_claim


TEST_CASES = [
    {
        "name": "Directly supported",
        "claim": "The platform provides lessons in regional languages.",
        "passage": (
            "The learning platform provides educational lessons "
            "in several regional languages to support local students."
        ),
        "expected": "supported",
    },
    {
        "name": "Keyword overlap but unrelated",
        "claim": "Rural students lack access to digital devices.",
        "passage": (
            "Rural students enjoy traditional cultural festivals "
            "and participate in local community celebrations."
        ),
        "expected": "unverified",
    },
    {
        "name": "Partially supported",
        "claim": (
            "The platform provides regional language lessons "
            "and adaptive quizzes."
        ),
        "passage": (
            "The platform provides educational lessons in regional "
            "languages for students."
        ),
        "expected": "partially_supported",
    },
    {
        "name": "Contradicted",
        "claim": "The platform is available offline.",
        "passage": (
            "The platform requires an active internet connection "
            "and cannot be accessed offline."
        ),
        "expected": "contradicted",
    },
        {
        "name": "Number directly supported",
        "claim": "The platform was launched in 2023.",
        "passage": "The platform was officially launched in 2023.",
        "expected": "supported",
    },
    {
        "name": "Android availability contradicted",
        "claim": "The application supports Android devices.",
        "passage": (
            "The application is currently available only on iOS "
            "and does not support Android devices."
        ),
        "expected": "contradicted",
    },
    {
        "name": "Video lessons partially supported",
        "claim": (
            "The platform offers video lessons and live teacher support."
        ),
        "passage": (
            "The platform provides recorded video lessons "
            "for students."
        ),
        "expected": "partially_supported",
    },
]


for case in TEST_CASES:
    claim = Claim(
        id=case["name"],
        text=case["claim"],
        agent="accuracy_test",
        kind="fact",
    )

    hits = [
        {
            "text": case["passage"],
            "metadata": {
                "source": "controlled_test",
                "page": 1,
            },
        }
    ]

    result = verify_claim(claim, hits=hits)

    print("\n" + "=" * 60)
    print("TEST:", case["name"])
    print("EXPECTED:", case["expected"])
    print("ACTUAL:", result.status)
    print("REASON:", result.reason)
    print("EVIDENCE:", result.evidence)
    print("RESULT:", "PASS" if result.status == case["expected"] else "MISMATCH")