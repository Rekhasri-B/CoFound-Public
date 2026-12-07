import re
from collections import Counter

from app.config import EVIDENCE_MAX_DISTANCE, EVIDENCE_TOP_K
from app.llm import client
from app.evidence.store import retrieve
from app.schemas import Claim

# Only claims about the outside world can be checked against documents.
# Assumptions and computed values are NOT verified here.
CHECKED_KINDS = ("fact", "estimate")

STATUSES = {"supported", "partially_supported", "contradicted", "unverified"}

TOP_K = EVIDENCE_TOP_K
PASSAGE_CHARS = 600      # how much of each passage the model reads
SNIPPET_CHARS = 300      # how much is saved for the dashboard


VERIFY_SYSTEM = """
You are CoFound's Evidence Verification Agent.

You check ONE claim against numbered evidence passages.
Judge ONLY from the passages. Never use your own knowledge.

Return ONLY valid JSON with exactly these fields:
{
    "status": "",
    "used_passages": [],
    "quote": "",
    "reason": ""
}

status must be exactly one of:
supported - the passages clearly back the WHOLE claim
partially_supported - the passages back only part of the claim
contradicted - the passages say something that conflicts with the claim
unverified - the passages are unrelated or not enough

used_passages: the numbers of the passages you relied on, for example [0, 2].
quote: for supported, partially_supported or contradicted, ONE sentence copied
EXACTLY, word for word, from a used passage, that speaks directly about the
claim. If you cannot find such a sentence, the status is unverified and the
quote is "".
reason: one short sentence.

Choose partially_supported ONLY if one clear part of the claim is backed
and another part is not. Do not choose it just because the passages are
general, or lack numbers that the claim never mentioned.
In used_passages list ONLY passages that directly say something about the
claim, not every passage by default.
If you are unsure, choose unverified.
For claims containing multiple features or statements, evaluate
each part separately. Choose supported only when the evidence
supports every important part. If one part is supported but
another important part is not supported, choose
partially_supported. Never ignore unsupported parts.
Keyword overlap alone is NOT evidence of support. A passage may contain
the same words or topic as the claim but still fail to support its meaning.
Check whether the passage directly establishes the specific statement
being made. Do not infer missing facts or treat related background
information as proof.
A claim naming a specific organisation, product or number is only
supported if a passage mentions that name or number.
IMPORTANT EXAMPLE:
Claim: "The clinic offers eye tests and free spectacles."
Evidence: "The clinic offers eye tests for villagers every Saturday."
Correct status: partially_supported.
Reason: The evidence supports eye tests, but does not establish that free spectacles are provided.
Do NOT mark this claim as supported just because one part matches.
"""



# ---------------------------------------------------------------- guards

MIN_QUOTE_WORDS = 5
MIN_CLAIM_WORDS_IN_QUOTE = 2

_STOPWORDS = {
    "the", "and", "for", "that", "with", "this", "from", "are", "was", "were",
    "will", "can", "has", "have", "had", "its", "their", "which", "such",
    "than", "then", "into", "more", "most", "also", "often", "due", "may",
    "who", "not", "but", "any", "all", "use", "used", "being", "been",
}


def _squash(text: str) -> str:
    """Lower-case and keep only letters and digits, so that line breaks,
    odd spacing from PDF extraction ('dispropor tionately') and curly
    quotes cannot hide a genuine match."""

    return re.sub(r"[^a-z0-9]", "", text.lower())


def quote_in_passages(quote: str, passage_texts: list[str]) -> bool:
    """Is the quote really inside one of the passages the model read?"""

    needle = _squash(quote)

    return bool(needle) and any(needle in _squash(p) for p in passage_texts)


def _content_words(text: str) -> set[str]:
    """Meaningful words, cut to 5 letters as a crude stem
    (student/students, personalized/personalised)."""

    return {
        w[:5] for w in re.findall(r"[a-z]{4,}", text.lower())
        if w not in _STOPWORDS
    }


def quote_is_about_claim(claim_text: str, quote: str) -> bool:
    """The quote must share enough meaningful words with the claim.
    This stops a real but unrelated sentence from being used as 'proof'."""

    shared = _content_words(claim_text) & _content_words(quote)

    return len(shared) >= MIN_CLAIM_WORDS_IN_QUOTE
# 'Name' or "Name" or “Name”. The lookarounds stop apostrophes inside words
# (students' needs, BYJU'S) from being read as quote marks.
_QUOTED = re.compile(
    r"""(?<!\w)'((?:[^'\n]|(?<=\w)'(?=\w)){3,60}?)'(?!\w)|"([^"\n]{3,60})"|“([^”\n]{3,60})”"""
)
_NUMBER = re.compile(
    r"(\d[\d,]*(?:\.\d+)?)\s*(%|percent|million|billion|crore|lakh|thousand)?",
    re.IGNORECASE,
)


def _searchable(text: str) -> str:
    """Lower-case and drop thousands separators so 1,00,000 matches 100000."""

    return re.sub(r"(?<=\d),(?=\d)", "", text.lower())


def specifics_in_claim(text: str) -> list[str]:
    """Quoted names and meaningful numbers that a source must contain
    before the claim can count as fully supported."""

    found = []

    for match in _QUOTED.finditer(text):
        name = next(g for g in match.groups() if g)
        found.append(name.strip())

    for match in _NUMBER.finditer(text):
        digits = match.group(1).replace(",", "")
        if match.group(2) or len(digits.replace(".", "")) >= 2:
            found.append(digits)

    return list(dict.fromkeys(found))       # remove repeats, keep order


def missing_specifics(claim_text: str, passage_texts: list[str]) -> list[str]:
    """Specifics from the claim that appear in none of the passages.

    This is a simple, deterministic safety net: a small model may say
    'supported' without noticing that a company name it was given does
    not appear in any evidence.
    """

    haystack = _searchable(" ".join(passage_texts))
    missing = []

    for item in specifics_in_claim(claim_text):
        needle = _searchable(item)
        if needle.replace(".", "").isdigit():
            found = re.search(rf"(?<![\d.]){re.escape(needle)}(?![\d])", haystack)
        else:
            found = needle in haystack
        if not found:
            missing.append(item)

    return missing

def find_unsupported_parts(
    claim_text: str,
    passage_texts: list[str],
) -> list[str]:
    """Parts of a claim joined by 'and' / 'as well as' that share NO
    meaningful word with the passages.

    Why: the 1.5B model marked "video lessons and live teacher support" as
    supported when the passage only mentioned video lessons. Only parts with
    zero overlap are reported, so a long claim whose wording differs a little
    from the passage is not punished.
    """

    parts = re.split(r"\band\b|\bas well as\b", claim_text, flags=re.IGNORECASE)

    if len(parts) < 2:
        return []

    evidence_words = _content_words(" ".join(passage_texts))
    unsupported = []

    for part in parts:
        words = _content_words(part)

        if len(words) < 2:        # too short to judge ("Hindi", "Tamil")
            continue

        if not (words & evidence_words):
            unsupported.append(part.strip())

    return unsupported


# ------------------------------------------------------------ verification

def _format_passages(hits: list[dict]) -> str:

    return "\n\n".join(
        f"[{i}] ({hit.get('title', 'untitled')}, {hit.get('tier', 'unknown')} source)\n"
        f"{hit['text'][:PASSAGE_CHARS]}"
        for i, hit in enumerate(hits)
    )


def _evidence_items(hits: list[dict], used: list[int]) -> list[dict]:
    """Source attribution saved on the claim. Metadata may be missing."""

    return [
        {
            "passage_index": i,
            "title": hits[i].get("title", "untitled"),
            "url": hits[i].get("url", ""),
            "tier": hits[i].get("tier", "unknown"),
            "year": hits[i].get("year"),
            "distance": round(float(hits[i].get("distance", 0.0)), 3),
            "snippet": hits[i]["text"][:SNIPPET_CHARS],
        }
        for i in used
    ]


def verify_claim(
    claim: Claim,
    k: int = TOP_K,
    max_distance: float | None = EVIDENCE_MAX_DISTANCE,
    hits: list[dict] | None = None,
) -> Claim:
    """Check one claim against the evidence store and set claim.status,
    claim.reason and claim.evidence.

    'supported' means supported by YOUR document collection, not proven
    true. Any failure ends as 'unverified', never as 'supported'.
    """

    if claim.kind not in CHECKED_KINDS:
        claim.status = "not_checked"
        claim.reason = "Only facts and estimates are checked against documents."
        claim.evidence = []
        return claim

    # A caller may pass the hits it already retrieved (so the label sheet and
    # the verifier are guaranteed to use the same passages).
    if hits is None:
        hits = retrieve(claim.text, k, max_distance)

    if not hits:
        claim.status = "unverified"
        claim.reason = "No relevant evidence passages were found."
        claim.evidence = []
        return claim

    try:
        data = client.call_llm_json(
            VERIFY_SYSTEM,
            f"CLAIM:\n{claim.text}\n\nPASSAGES:\n{_format_passages(hits)}",
            retries=1,
            num_predict=250,
        )
    except (client.LLMError, ValueError) as exc:
        claim.status = "unverified"
        claim.reason = f"Verifier failed: {exc}"
        claim.evidence = []
        return claim

    status = str(data.get("status", "")).strip().lower()
    if status not in STATUSES:
        status = "unverified"

    used = data.get("used_passages")
    used = list(dict.fromkeys(
        i for i in used
        if isinstance(i, int) and not isinstance(i, bool) and 0 <= i < len(hits)
    )) if isinstance(used, list) else []

    reason = str(data.get("reason", "")).strip()

    # Rule 1: a verdict must cite at least one passage.
    if status != "unverified" and not used:
        status = "unverified"
        reason = "The model gave a verdict without citing any passage. " + reason

    # Rule 1b: a verdict must be backed by a quote that exists in the passages,
    # is long enough to mean something, and is about the claim.
    quote = str(data.get("quote") or "").strip()

    if status != "unverified":
        shown = [hits[i]["text"][:PASSAGE_CHARS] for i in used]
        problem = ""

        if len(quote.split()) < MIN_QUOTE_WORDS:
            problem = "no usable supporting quote was given"
        elif not quote_in_passages(quote, shown):
            problem = "the quote does not appear word for word in the cited passages"
        elif not quote_is_about_claim(claim.text, quote):
            problem = "the quote is not about the claim"

        if problem:
            status = "unverified"
            reason = f"Downgraded to unverified: {problem}. Model said: {reason}"
            quote = ""

    # Rule 2: names and numbers in the claim must appear in the cited text.
    if status in ("supported", "partially_supported") and used:
        missing = missing_specifics(claim.text, [hits[i]["text"] for i in used])
        if missing:
            if status == "supported":
                status = "partially_supported"
            reason = (
                f"{reason} Not found in the cited passages: "
                f"{', '.join(repr(m) for m in missing[:4])}."
            ).strip()

    # Rule 3: if the claim joins several statements with "and", every part
    # must share at least one meaningful word with the cited passages.
    if status == "supported" and used:
        unsupported = find_unsupported_parts(
            claim.text, [hits[i]["text"] for i in used]
        )
        if unsupported:
            status = "partially_supported"
            reason = (
                f"{reason} No support found in the cited passages for: "
                f"{', '.join(repr(u) for u in unsupported[:3])}."
            ).strip()


    claim.status = status
    claim.reason = reason
    claim.evidence = _evidence_items(hits, used)

    # Keep the quote so a human can judge it in the label sheet.
    if quote and claim.evidence:
        for evidence_item in claim.evidence:
            passage_index = evidence_item["passage_index"]

            if quote_in_passages(quote, [hits[passage_index]["text"]]):
                evidence_item["quote"] = quote
                break
    return claim


def verify_claims(claims: list[Claim], **kwargs) -> list[Claim]:
    """Verify every checkable claim. One failure never stops the rest."""

    for claim in claims:
        verify_claim(claim, **kwargs)

    return claims


def verification_summary(claims: list[Claim]) -> dict:
    """Counts and rates over the claims that were eligible for checking."""

    checked = [c for c in claims if c.kind in CHECKED_KINDS]
    counts = Counter(c.status for c in checked)
    n = len(checked)

    return {
        "n_checked": n,
        "counts": dict(counts),
        "supported_rate": counts["supported"] / n if n else 0.0,
        "unsupported_rate": (
            (counts["unverified"] + counts["contradicted"]) / n if n else 0.0
        ),
    }

