"""Check saved claims against your evidence documents (Phase 4)."""

import csv
import json

from app.config import BASE_DIR, EVIDENCE_MAX_DISTANCE, EVIDENCE_TOP_K
from app.evidence.store import retrieve
from app.evidence.verifier import (
    CHECKED_KINDS, PASSAGE_CHARS, verify_claim, verification_summary
)
from app.schemas import Claim


def main():
    path = BASE_DIR / "results" / "last_claims.json"

    if not path.exists():
        print("Run: python -m scripts.run_experiment first.")
        return

    claims = [
        Claim(**row)
        for row in json.loads(path.read_text(encoding="utf-8"))
    ]
    checkable = [c for c in claims if c.kind in CHECKED_KINDS]

    print(f"{len(claims)} claims, {len(checkable)} are facts/estimates to verify.")
    print(f"EVIDENCE_TOP_K = {EVIDENCE_TOP_K}, "
          f"EVIDENCE_MAX_DISTANCE = {EVIDENCE_MAX_DISTANCE}\n")

    retrieved_by_claim = {}

    for claim in checkable:
        # Retrieve ONCE. The verifier receives exactly these passages, so the
        # label sheet shows what the model saw.
        hits = retrieve(claim.text, EVIDENCE_TOP_K, EVIDENCE_MAX_DISTANCE)

        distances = [round(float(h["distance"]), 2) for h in hits]

        retrieved_by_claim[claim.id] = " || ".join(
            f"[{i}] {h.get('title', 'untitled')} "
            f"(distance={float(h['distance']):.3f}): "
            f"{h.get('text', '')[:PASSAGE_CHARS]}"
            for i, h in enumerate(hits)
        )

        verify_claim(claim, hits=hits)

        print(f"[{claim.id}] {claim.status.upper()} (distances: {distances})")
        print(f"  Claim : {claim.text}")
        print(f"  Reason: {claim.reason}")

        for ev in claim.evidence:
            print(f"  Source: {ev['title']} [{ev['tier']}] d={ev['distance']}")
            print(f"          \"{ev['snippet'][:250]}...\"")
            if ev.get("quote"):
                print(f"  QUOTE : \"{ev['quote']}\"")

        print()

    print("SUMMARY:", verification_summary(claims))

    out = BASE_DIR / "results" / "verified_claims.json"
    out.write_text(
        json.dumps([c.model_dump() for c in claims], indent=2),
        encoding="utf-8"
    )
    print("Saved:", out)

    # Human evaluation sheet. Close it in Excel before running this again.
    labels = BASE_DIR / "results" / "verification_labels.csv"

    with open(labels, "w", newline="", encoding="utf-8-sig") as file:
        writer = csv.writer(file)

        writer.writerow([
            "claim_id", "claim", "model_status", "model_reason",
            "retrieved_passages", "cited_passages", "model_quote",
            "human_status", "notes"
        ])

        for c in checkable:
            cited = " || ".join(
                f"[{e.get('passage_index', '?')}] "
                f"{e.get('title', 'untitled')}: {e.get('snippet', '')}"
                for e in c.evidence
            )

            writer.writerow([
                c.id, c.text, c.status, c.reason,
                retrieved_by_claim.get(c.id, ""), cited,
                next((e["quote"] for e in c.evidence if e.get("quote")), ""),
                "", ""
            ])

    print("Label sheet:", labels)


if __name__ == "__main__":
    main()
