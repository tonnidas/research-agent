import pytest

from research_agent.pipeline.chunk import chunk_paper, count_tokens
from research_agent.pipeline.parse import Paragraph, ParsedPaper, Section

SENTENCE = "Graph views share structure across augmentations. "


def paper(sections):
    return ParsedPaper("p1", "corpus/p1.pdf", "T", 3, 10.0, False, sections)


def test_chunks_respect_target_and_overlap():
    paras = [Paragraph(SENTENCE * 10, 1), Paragraph(SENTENCE * 10, 2)]
    chunks = chunk_paper(paper([Section(1, "1 Intro", "introduction", 1, 2, paras)]), 40, 10)
    assert len(chunks) > 2
    assert all(c.token_count <= 40 for c in chunks)
    # Consecutive chunks share overlap text.
    first_tail = chunks[0].text.split(". ")[-1]
    assert first_tail.strip(". ") in chunks[1].text
    assert [c.id for c in chunks[:2]] == ["p1:1:0", "p1:1:1"]


def test_page_range_spans_paragraphs():
    paras = [Paragraph(SENTENCE, 1), Paragraph(SENTENCE, 2)]
    (chunk,) = chunk_paper(paper([Section(0, "Abstract", "abstract", 1, 2, paras)]), 400, 50)
    assert (chunk.page_start, chunk.page_end) == (1, 2)
    assert "\n\n" in chunk.text  # paragraph break kept


def test_references_and_empty_sections_skipped():
    sections = [
        Section(0, "Abstract", "abstract", 1, 1, [Paragraph(SENTENCE, 1)]),
        Section(1, "Appendix", "appendix", 2, 2, []),
        Section(2, "References", "references", 3, 3, [Paragraph("[1] A. B. 2020.", 3)]),
    ]
    chunks = chunk_paper(paper(sections), 400, 50)
    assert [c.section_kind for c in chunks] == ["abstract"]


def test_chunks_never_cross_sections():
    sections = [
        Section(0, "A", "abstract", 1, 1, [Paragraph(SENTENCE * 3, 1)]),
        Section(1, "B", "introduction", 1, 1, [Paragraph(SENTENCE * 3, 1)]),
    ]
    chunks = chunk_paper(paper(sections), 400, 50)
    assert [c.section_index for c in chunks] == [0, 1]


def test_long_sentence_is_split():
    words = " ".join(f"w{i}" for i in range(100))
    sections = [Section(0, "A", "abstract", 1, 1, [Paragraph(words, 1)])]
    chunks = chunk_paper(paper(sections), 30, 0)
    assert all(c.token_count <= 30 for c in chunks)
    assert sum(c.token_count for c in chunks) == count_tokens(words)


def test_overlap_must_be_smaller_than_target():
    with pytest.raises(ValueError):
        chunk_paper(paper([]), 50, 50)
