"""Compare the verifier with your own labels.

1. python -m scripts.run_verification   (writes results/verification_labels.csv)
2. Open that CSV in Excel. Read each claim and its snippets, then fill the
   human_status column with ONE of:
   supported / partially_supported / contradicted / unverified
   Judge only from the snippets shown, exactly as the verifier had to.
3. python -m scripts.score_verifier
"""

import csv

from app.config import BASE_DIR
from app.evaluation.verifier_scoring import score_verifier, LABELS


def main():
    path = BASE_DIR / "results" / "verification_labels.csv"

    if not path.exists():
        print("Run: python -m scripts.run_verification first.")
        return

    with open(path, newline="", encoding="utf-8-sig") as file:
        rows = list(csv.DictReader(file))

    pairs, skipped = [], 0

    for row in rows:
        human = (row.get("human_status") or "").strip().lower()
        if human in LABELS:
            pairs.append((human, row["model_status"]))
        elif human:
            print(f"Ignored {row['claim_id']}: '{human}' is not one of {LABELS}")
            skipped += 1

    print(f"{len(pairs)} labelled rows ({len(rows) - len(pairs) - skipped} still blank).")

    for key, value in score_verifier(pairs).items():
        print(f"{key}: {value}")


if __name__ == "__main__":
    main()
