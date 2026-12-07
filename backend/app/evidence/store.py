
import chromadb
from app.config import CHROMA_DIR, EVIDENCE_POOL_FACTOR
from app.evidence.filters import is_low_content

_client = None


def get_collection():
    """Connect to ChromaDB and create the evidence collection."""

    global _client

    if _client is None:
        _client = chromadb.PersistentClient(
            path=str(CHROMA_DIR)
        )

    return _client.get_or_create_collection("evidence")


def retrieve(
    query: str,
    k: int = 3,
    max_distance: float | None = None,
    drop_low_content: bool = True,
) -> list[dict]:
    """Retrieve the most relevant evidence passages.

    max_distance: passages farther away than this are dropped (smaller =
        stricter).
    drop_low_content: title pages, contents and copyright text are removed.
        More candidates are fetched first so that k useful passages are
        still returned afterwards.
    """

    col = get_collection()

    if col.count() == 0:
        return []

    pool = k * EVIDENCE_POOL_FACTOR if drop_low_content else k

    results = col.query(
        query_texts=[query],
        n_results=min(pool, col.count())
    )

    hits = []

    for doc, meta, dist in zip(
        results["documents"][0],
        results["metadatas"][0],
        results["distances"][0]
    ):
        if max_distance is not None and dist > max_distance:
            continue

        if drop_low_content and is_low_content(doc):
            continue

        hits.append({
            "text": doc,
            "distance": dist,
            **meta
        })

        if len(hits) == k:
            break

    return hits
