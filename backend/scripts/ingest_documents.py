
import csv

from app.config import DATA_DIR
from app.data_prep.preprocess import clean_text, chunk_words
from app.evidence.store import get_collection


def main():
    raw_dir = DATA_DIR / "raw"
    text_dir = raw_dir / "texts"
    csv_path = raw_dir / "sources.csv"

    if not csv_path.exists():
        print("ERROR: sources.csv not found.")
        return

    if not text_dir.exists():
        print("ERROR: Texts folder not found.")
        return

    col = get_collection()

    total_chunks = 0
    successful = 0
    failed = 0

    with open(csv_path, newline="", encoding="utf-8-sig") as file:
        reader = csv.DictReader(file)

        required = {"filename", "title", "url", "tier", "year"}

        if not required.issubset(reader.fieldnames or []):
            print("ERROR: Invalid sources.csv headers.")
            print("Expected:", sorted(required))
            print("Found:", reader.fieldnames)
            return

        for row in reader:
            filename = (row.get("filename") or "").strip()

            if not filename:
                continue

            path = text_dir / filename

            if not path.exists():
                print(f"MISSING: {filename}")
                failed += 1
                continue

            try:
                text = path.read_text(encoding="utf-8")
                text = clean_text(text)

                chunks = chunk_words(text)

                if not chunks:
                    print(f"EMPTY: {filename}")
                    failed += 1
                    continue

                metadata = {
                    "filename": filename,
                    "title": (row.get("title") or "").strip() or filename,
                    "tier": (row.get("tier") or "").strip() or "unverified"
                }

                url = (row.get("url") or "").strip()
                if url:
                    metadata["url"] = url

                year = (row.get("year") or "").strip()
                if year.isdigit():
                    metadata["year"] = int(year)

                # Remove old chunks before storing updated ones
                col.delete(where={"filename": filename})

                # Create a unique ID for each chunk
                ids = [
                    f"{filename}-{i}"
                    for i in range(len(chunks))
                ]

                # Store chunks in ChromaDB
                col.upsert(
                    ids=ids,
                    documents=chunks,
                    metadatas=[metadata] * len(chunks)
                )

                total_chunks += len(chunks)
                successful += 1

                print(f"Stored: {filename} ({len(chunks)} chunks)")

            except Exception as error:
                print(f"FAILED: {filename} - {error}")
                failed += 1

    print("\nIngestion complete!")
    print(f"Successful documents: {successful}")
    print(f"Failed documents: {failed}")
    print(f"Total chunks stored: {total_chunks}")
    print(f"ChromaDB collection size: {col.count()}")


if __name__ == "__main__":
    main()
