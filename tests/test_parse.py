import pytest
from conftest import LOREM, make_pdf

from research_agent.pipeline.parse import (
    ParsedPaper,
    _join_lines,
    classify_section,
    heading_title,
    paper_id_for,
    parse_pdf,
)


def test_sections_kinds_and_pages(sample_pdf):
    paper = parse_pdf(sample_pdf, "ab" * 32, "corpus/x.pdf")
    assert paper.paper_id == "2010.13902"
    assert paper.title == "A Study of Graph Views"
    assert not paper.used_page_fallback
    got = [(s.kind, s.title, s.page_start, s.page_end) for s in paper.sections]
    assert got == [
        ("front", "Front matter", 1, 1),
        ("abstract", "Abstract", 1, 1),
        ("introduction", "1 Introduction", 1, 1),
        ("method", "2 Method", 2, 2),
        ("experiments", "3 Experiments", 3, 3),
        ("references", "References", 3, 3),
    ]
    # Subsection headings stay inside their parent section's text.
    method = paper.sections[3]
    assert any("2.1 Augmentations" in p.text for p in method.paragraphs)


def test_round_trip_dict(sample_pdf):
    paper = parse_pdf(sample_pdf, "ab" * 32, "corpus/x.pdf")
    assert ParsedPaper.from_dict(paper.to_dict()) == paper


def test_page_fallback_when_no_headings(tmp_path):
    pdf = make_pdf(tmp_path / "plain.pdf", [[(LOREM, 10)], [(LOREM, 10)]])
    paper = parse_pdf(pdf, "cd" * 32, "corpus/plain.pdf")
    assert paper.used_page_fallback
    assert [s.kind for s in paper.sections] == ["page", "page"]
    assert paper.paper_id == "sha256:" + "cd" * 6


def test_join_lines_rejoins_hyphenated_words():
    assert _join_lines(["graph con-", "trastive learning"]) == "graph contrastive learning"
    assert _join_lines(["self-", "Supervised"]) == "self- Supervised"


@pytest.mark.parametrize(
    ("text", "size", "bold", "expected"),
    [
        ("1 Introduction", 12, False, True),
        ("3. Methodology", 12, False, True),
        ("A Dataset Details", 12, False, True),
        ("Abstract", 12, False, True),
        ("3.1 Preliminaries", 12, False, False),  # subsection
        ("2 Method", 10, True, True),  # bold numbered at body size
        ("2 Method", 10, False, False),
        ("∥ k=1", 12, False, False),  # math, not a heading
        ("This is a long sentence that happens to use a larger font size", 12, False, False),
    ],
)
def test_heading_title(text, size, bold, expected):
    assert (heading_title(text, size, bold, body_size=10) is not None) == expected


@pytest.mark.parametrize(
    ("title", "after_refs", "kind"),
    [
        ("2 Related Work", False, "related_work"),
        ("3 THE PROPOSED METHOD", False, "method"),
        ("4 EVALUATION", False, "experiments"),
        ("Discussions on Broader Impact", False, "back_matter"),
        ("B Implementation", False, "appendix"),
        ("Appendix of ProGCL", True, "appendix"),
        ("3 Deep Graph Views", False, "body"),
    ],
)
def test_classify_section(title, after_refs, kind):
    assert classify_section(title, after_refs) == kind


def test_paper_id_from_first_page(tmp_path):
    path = tmp_path / "paper.pdf"
    assert paper_id_for(path, "arXiv:2110.02027v3 [cs.AI]", "ef" * 32) == "2110.02027"
