import httpx
import pytest

from research_agent.pipeline import metadata as md
from research_agent.pipeline.metadata import (
    MetadataError,
    OpenAlexClient,
    PaperMetadata,
    find_citations,
    parse_work,
    title_similarity,
)
from research_agent.pipeline.parse import ParsedPaper

# Shape of an OpenAlex /works response, trimmed to the selected fields.
WORK = {
    "id": "https://openalex.org/W3033039844",
    "doi": "https://doi.org/10.48550/arxiv.2006.04131",
    "title": "Deep Graph Contrastive Representation Learning",
    "publication_year": 2020,
    "primary_location": {"source": {"display_name": "arXiv"}},
    "authorships": [
        {
            "author": {
                "id": "https://openalex.org/A5015101640",
                "display_name": "Yanqiao Zhu",
                "orcid": "https://orcid.org/0000-0003-2205-5304",
            },
            "institutions": [
                {
                    "id": "https://openalex.org/I19820366",
                    "display_name": "Chinese Academy of Sciences",
                    "country_code": "CN",
                }
            ],
        },
        {"author": {"id": None, "display_name": "Casanova, A"}, "institutions": []},
    ],
    "referenced_works": ["https://openalex.org/W2766453196"],
}


def paper(pid="2006.04131", title="Deep Graph Contrastive Representation Learning"):
    return ParsedPaper(pid, f"corpus/{pid}.pdf", title, 17, 10.0, False, [])


def test_parse_work():
    meta = parse_work(WORK, "arxiv_doi")
    assert meta.openalex_id == "W3033039844"
    assert meta.venue == "arXiv"
    assert meta.referenced_works == ["W2766453196"]
    first, second = meta.authors
    assert (first.id, first.name, first.position) == ("A5015101640", "Yanqiao Zhu", 0)
    assert first.institutions[0].id == "I19820366"
    assert (second.id, second.name) == ("unlinked:a-casanova", "A Casanova")
    assert PaperMetadata.from_dict(meta.to_dict()) == meta


def client_with(handler):
    return OpenAlexClient(
        mailto="me@example.com", client=httpx.Client(transport=httpx.MockTransport(handler))
    )


def test_lookup_by_arxiv_doi():
    seen = []

    def handler(request):
        seen.append(request)
        return httpx.Response(200, json=WORK)

    meta = client_with(handler).lookup(paper())
    assert meta.matched_by == "arxiv_doi"
    assert seen[0].url.path == "/works/doi:10.48550/arXiv.2006.04131"
    assert seen[0].url.params["mailto"] == "me@example.com"


def test_lookup_falls_back_to_title_search():
    def handler(request):
        if request.url.path.startswith("/works/doi:"):
            return httpx.Response(404)
        other = {**WORK, "title": "Something Else Entirely"}
        return httpx.Response(200, json={"results": [other, WORK]})

    meta = client_with(handler).lookup(paper())
    assert meta.matched_by == "title_search"
    assert meta.openalex_id == "W3033039844"


def test_title_search_rejects_weak_matches():
    def handler(request):
        return httpx.Response(200, json={"results": [{**WORK, "title": "Graph Learning"}]})

    assert client_with(handler).lookup(paper("sha256:abc", WORK["title"])) is None


def test_retries_rate_limit_then_succeeds(monkeypatch):
    monkeypatch.setattr(md.time, "sleep", lambda s: None)
    calls = {"n": 0}

    def handler(request):
        calls["n"] += 1
        return httpx.Response(429) if calls["n"] == 1 else httpx.Response(200, json=WORK)

    assert client_with(handler).lookup(paper()) is not None
    assert calls["n"] == 2


def test_gives_up_after_retries(monkeypatch):
    monkeypatch.setattr(md.time, "sleep", lambda s: None)
    with pytest.raises(MetadataError):
        client_with(lambda r: httpx.Response(503)).lookup(paper())


def test_title_similarity():
    assert title_similarity("GRAPH ATTENTION NETWORKS", "Graph Attention Networks") == 1.0
    assert title_similarity("Graph Attention Networks", "Gated Graph Networks") < 0.9


def test_find_citations_by_id_and_title():
    papers = {
        "gat": {
            "openalex_id": "W1",
            "referenced_works": [],
            "title": "Graph Attention Networks",
            "references_text": "",
        },
        "grace": {
            "openalex_id": "W2",
            "referenced_works": ["W9"],
            "title": "Deep Graph Contrastive Representation Learning",
            "references_text": "[3] P. Velickovic. Graph attention networks. ICLR 2018.",
        },
        "gca": {
            "openalex_id": "W3",
            "referenced_works": ["W2"],
            "title": "GCA",
            "references_text": "Gated graph attention networks for X",
        },
    }
    edges = find_citations(papers)
    assert ("grace", "gat", "reference_title") in edges
    assert ("gca", "grace", "openalex") in edges
    # "graph attention networks" inside a longer title still matches as a phrase;
    # titles under 3 words never match ("GCA").
    assert not any(cited == "gca" for _, cited, _ in edges)
