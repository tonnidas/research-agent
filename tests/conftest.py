from pathlib import Path

import pymupdf
import pytest

LOREM = (
    "Graph contrastive learning maximizes agreement between two augmented views of a graph. "
    "We study how augmentations affect node representations on citation networks. "
    "Our method removes edges and masks node features to create the two views. "
)


def make_pdf(path: Path, pages: list[list[tuple[str, float]]]) -> Path:
    """Write a PDF where each page is a list of (text, font size) blocks."""
    doc = pymupdf.open()
    for blocks in pages:
        page = doc.new_page(width=612, height=792)
        y = 72.0
        for text, size in blocks:
            height = 14 * size if size <= 10 else 2.2 * size
            rect = pymupdf.Rect(72, y, 540, y + height)
            page.insert_textbox(rect, text, fontsize=size, fontname="helv")
            y += height + 12
    doc.save(path)
    doc.close()
    return path


def paper_pages(paragraph: str = LOREM) -> list[list[tuple[str, float]]]:
    return [
        [
            ("A Study of Graph Views", 17),
            ("Jane Doe, Example University", 10),
            ("Abstract", 12),
            (paragraph, 10),
            ("1 Introduction", 12),
            (paragraph * 2, 10),
        ],
        [
            ("2 Method", 12),
            (paragraph * 3, 10),
            ("2.1 Augmentations", 10),
            (paragraph, 10),
        ],
        [
            ("3 Experiments", 12),
            (paragraph * 2, 10),
            ("References", 12),
            ("[1] A. Author. A paper about graphs. 2020.", 10),
        ],
    ]


@pytest.fixture
def sample_pdf(tmp_path) -> Path:
    return make_pdf(tmp_path / "2010.13902v3.pdf", paper_pages())
