
from app.evidence.store import retrieve


def main():
    query = "What are the major challenges affecting digital education adoption in rural India?"

    print("\nSearching CoFound's evidence database...")
    print(f"Query: {query}\n")

    results = retrieve(query, k=3)

    if not results:
        print("No relevant evidence found.")
        return

    for i, result in enumerate(results, start=1):
        print(f"\n--- Result {i} ---")
        print(f"Source: {result.get('title')}")
        print(f"Filename: {result.get('filename')}")
        print(f"Relevance distance: {result.get('distance')}")
        print(f"Evidence:\n{result.get('text')}")


if __name__ == "__main__":
    main()
