"""Measure how well the verifier agrees with a human (Phase 4 validation).

Why this matters: System C's results depend on the verifier. If you do not
measure the verifier itself, you cannot say what its numbers mean.
"""

from collections import Counter

from sklearn.metrics import cohen_kappa_score

LABELS = ("supported", "partially_supported", "contradicted", "unverified")


def score_verifier(pairs: list[tuple[str, str]]) -> dict:
    """pairs = [(human_label, model_label), ...]"""

    pairs = [(h, m) for h, m in pairs if h in LABELS and m in LABELS]
    n = len(pairs)

    if n == 0:
        return {"n": 0}

    human = [h for h, _ in pairs]
    model = [m for _, m in pairs]

    def any_support(label):          # supported or partially_supported
        return label in ("supported", "partially_supported")

    try:
        kappa = float(cohen_kappa_score(human, model))
    except ValueError:
        kappa = None
    if kappa is not None and kappa != kappa:      # NaN (only one label used)
        kappa = None

    return {
        "n": n,
        "exact_accuracy": sum(h == m for h, m in pairs) / n,
        # Does the verifier at least separate "has some evidence" from "none"?
        "any_support_accuracy": sum(any_support(h) == any_support(m) for h, m in pairs) / n,
        "cohen_kappa": kappa,
        "confusion": {f"human={h} | model={m}": c for (h, m), c in Counter(pairs).items()},
    }
