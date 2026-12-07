"""Verifier accuracy on cases that are NOT in the verifier prompt.

    python -m scripts.test_verifier_heldout

Your older scripts/test_verifier_accuracy.py has 7 cases and one of them was
copied word for word into the prompt, so it measured memory, not skill.
These 12 are new (3 per label). Add more of your own: 40+ gives a number you
can trust. Compare the score before/after changing the model or the prompt.
"""

from collections import Counter

from app.evaluation.verifier_scoring import score_verifier
from app.evidence.verifier import verify_claim
from app.schemas import Claim

CASES = [
    # claim, passage, expected
    ("The library offers free internet access to members.",
     "Members of the library can use the internet for free at all branches.", "supported"),
    ("The bus service runs every 20 minutes during peak hours.",
     "During peak hours a bus departs every 20 minutes on this route.", "supported"),
    ("The bank charges no fee for opening a savings account.",
     "Opening a savings account is free of charge at the bank.", "supported"),

    ("The hospital has 24-hour emergency care and a free ambulance service.",
     "The hospital provides emergency care at all hours of the day.", "partially_supported"),
    ("Farmers can sell vegetables directly to restaurants and receive payment within two days.",
     "The app lets farmers sell their vegetables directly to restaurants.", "partially_supported"),
    ("The course covers Python basics and machine learning.",
     "The course teaches the basics of Python programming.", "partially_supported"),

    ("The museum is open on Mondays.",
     "The museum is closed on Mondays and open from Tuesday to Sunday.", "contradicted"),
    ("Delivery is free for every order.",
     "A delivery charge of 40 rupees applies to every order.", "contradicted"),
    ("The app works without an internet connection.",
     "The app cannot be used unless the phone is connected to the internet.", "contradicted"),

    ("The company has more than 500 employees.",
     "The company was founded in 2015 and is based in Pune.", "unverified"),
    ("Farmers in the region prefer organic fertilizer.",
     "The region receives heavy rainfall between June and September.", "unverified"),
    ("The school has a computer lab.",
     "The school was established in 1990 and has twelve classrooms.", "unverified"),
]


def main():
    pairs = []

    for i, (claim_text, passage, expected) in enumerate(CASES, 1):
        claim = Claim(id=f"heldout-{i}", text=claim_text, agent="test", kind="fact")
        result = verify_claim(claim, hits=[{"text": passage, "title": "test"}])
        pairs.append((expected, result.status))
        mark = "ok  " if result.status == expected else "MISS"
        print(f"{mark} expected={expected:20} got={result.status:20} {claim_text[:60]}")

    print()
    for key, value in score_verifier(pairs).items():
        print(f"{key}: {value}")

    wrong = Counter(f"{e} -> {g}" for e, g in pairs if e != g)
    if wrong:
        print("\nMistakes:", dict(wrong))


if __name__ == "__main__":
    main()
