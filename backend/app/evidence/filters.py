"""Remove passages that carry no evidence (title pages, contents, copyright).

Your log showed that title pages such as "INDIA REPORT DIGITAL EDUCATION 2021
India Report Digital Education ..." were retrieved for claims about rural
access and adaptive learning. They match any query that shares a few words
with the report title, but they say nothing, so the verifier had nothing to
judge. This is a cheap, deterministic filter applied after retrieval.
"""

import re

BOILERPLATE_PHRASES = (
    "suggested citation",
    "all rights reserved",
    "table of contents",
    "© copyright",
    "isbn",
)


def is_low_content(text: str) -> bool:
    """True for title pages, running headers and similar non-evidence text."""

    lowered = text.lower()

    if any(phrase in lowered for phrase in BOILERPLATE_PHRASES):
        return True

    words = re.findall(r"[A-Za-z]{2,}", text)
    if len(words) < 12:
        return True

    # Title pages repeat the same few words (the running header).
    unique_ratio = len({w.lower() for w in words}) / len(words)
    if unique_ratio < 0.5:
        return True

    # Mostly ALL-CAPS words = a heading block, not prose.
    caps_ratio = sum(w.isupper() and len(w) > 2 for w in words) / len(words)
    return caps_ratio > 0.25
