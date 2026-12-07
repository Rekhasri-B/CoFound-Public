import sys
import types

try:
    import chromadb  # noqa: F401
except ImportError:
    sys.modules["chromadb"] = types.ModuleType("chromadb")

from app.evidence import store
from app.evidence.filters import is_low_content

# Passages copied from the real label sheet.
TITLE_PAGE = ("INDIA REPORT DIGITAL EDUCATION 2021 India Report Digital Education "
              "REMOTE LEARNING INITIATIVES ACROSS INDIA DEPARTMENT OF SCHOOL EDUCATION & "
              "LITERACY MINISTRY OF EDUCATION GOVERNMENT OF INDIA JULY 2021 INDIA REPORT "
              "DIGITAL EDUCATION 2021 JULY 2021 DEPARTMENT OF SCHOOL EDUCATION & LITERACY "
              "MINISTRY OF EDUCATION GOVERNMENT OF INDIA INDIA REPORT DIGITAL EDUCATION 2021 "
              "© Copyright- 2021- Department of School Education and Literacy")
INTRO = ("6 INDIA REPORT DIGITAL EDUCATION 2021 INTRODUCTION 7 INDIA REPORT DIGITAL "
         "EDUCATION 2021 A Glance The India report on Digital Education is an attempt "
         "to capture and compile all initiatives taken by the Education departments")
REAL_EVIDENCE = [
    "Government of India has made AI a national priority through the IndiaAI Mission and the establishment of the AI Center of Excellence for Education. Despite this promise, EdTech adoption remains uneven. Solutions continue to disproportionately serve high- and middle-income, english-speaking users.",
    "In a Nut Shell Schools and education systems are getting on track now to realize technology's potential owing to its diverse reach. Gaps in the digital skills of both teachers and students, difficulties in locating high-quality digital learning resources and software, a lack of clarity over learning goals",
    "Status of Education Report (ASER) 2024 reports that 73% of Grade 3 students in rural India cannot read a Grade 2-level text and 66% are unable to perform simple Subtraction. In a system where learning deficits are compounded by systemic challenges, EdTech has the power to democratise access",
]


def test_title_pages_are_low_content():
    assert is_low_content(TITLE_PAGE)
    assert is_low_content(INTRO)


def test_real_evidence_is_kept():
    for text in REAL_EVIDENCE:
        assert not is_low_content(text), text[:50]


def test_short_fragments_are_low_content():
    assert is_low_content("Page 12")


class FakeCollection:
    def __init__(self, docs):
        self.docs = docs

    def count(self):
        return len(self.docs)

    def query(self, query_texts, n_results):
        docs = self.docs[:n_results]
        return {
            "documents": [docs],
            "metadatas": [[{"title": "T"} for _ in docs]],
            "distances": [[0.5 + i * 0.01 for i in range(len(docs))]],
        }


def test_retrieve_skips_title_pages_and_still_returns_k(monkeypatch):
    docs = [TITLE_PAGE, INTRO] + REAL_EVIDENCE
    monkeypatch.setattr(store, "get_collection", lambda: FakeCollection(docs))

    hits = store.retrieve("rural access", k=3)

    assert [h["text"] for h in hits] == REAL_EVIDENCE


def test_retrieve_can_keep_everything(monkeypatch):
    docs = [TITLE_PAGE] + REAL_EVIDENCE
    monkeypatch.setattr(store, "get_collection", lambda: FakeCollection(docs))

    assert len(store.retrieve("x", k=2, drop_low_content=False)) == 2


def test_retrieve_respects_distance_cutoff(monkeypatch):
    monkeypatch.setattr(store, "get_collection", lambda: FakeCollection(REAL_EVIDENCE))

    assert len(store.retrieve("x", k=3, max_distance=0.505)) == 1
