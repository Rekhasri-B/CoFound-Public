import re


def clean_text(text: str) -> str:
    """Clean extracted document text."""

    text = text.replace("\r\n", "\n")
    text = text.replace("\x00", "")

    # Remove excessive spaces
    text = re.sub(r"[ \t]+", " ", text)

    # Remove excessive blank lines
    text = re.sub(r"\n{3,}", "\n\n", text)

    return text.strip()


def chunk_words(text: str, size: int = 200, overlap: int = 40) -> list[str]:
    """Split text into overlapping word chunks."""

    if size <= 0 or overlap < 0 or overlap >= size:
        raise ValueError("Invalid chunk size or overlap.")

    words = text.split()
    chunks = []

    step = size - overlap

    for start in range(0, len(words), step):
        piece = words[start : start + size]

        if piece:
            chunks.append(" ".join(piece))

        if start + size >= len(words):
            break

    return chunks
