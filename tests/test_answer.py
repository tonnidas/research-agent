from conftest import FakeLLM

from research_agent.answer import NOT_SUPPORTED, ask
from research_agent.db import EmbeddingMeta
from research_agent.models import LangChainEmbedder
from research_agent.retrieval.evidence import check_citations, format_evidence


def chunk(cid, text, section="2 Method", kind="method", pages=(2, 2)):
    return {
        "id": cid,
        "text": text,
        "section_title": section,
        "section_kind": kind,
        "page_start": pages[0],
        "page_end": pages[1],
        "section_index": 1,
    }


def loaded_store(fake_store, fake_embedder):
    chunks = [
        chunk("p1:1:0", "GRACE removes edges and masks node features to build two views."),
        chunk("p1:2:0", "GRACE is evaluated on Cora Citeseer and PubMed.", "4 Experiments"),
        chunk("p2:1:0", "Attention weights neighbors differently in graph attention."),
    ]
    fake_store.ensure_schema(EmbeddingMeta(fake_embedder.id, 16))
    by_paper = {"p1": chunks[:2], "p2": chunks[2:]}
    for pid, rows in by_paper.items():
        paper = {"id": pid, "title": f"Paper {pid}", "file": f"corpus/{pid}.pdf", "num_pages": 9}
        vectors = fake_embedder.embed_documents([c["text"] for c in rows])
        fake_store.replace_paper_chunks(paper, rows, vectors)
    return fake_store


def run_ask(store, emb, reply, k=3):
    llm = FakeLLM(reply)
    result = ask(
        "Which datasets evaluate GRACE?", store=store, emb=emb, llm=llm, llm_id="fake/llm", top_k=k
    )
    return result, llm


def test_answer_with_citations(fake_store, fake_embedder):
    store = loaded_store(fake_store, fake_embedder)
    result, llm = run_ask(store, fake_embedder, "GRACE uses Cora, Citeseer, and PubMed [1].")
    assert not result.refused
    assert [c.number for c in result.citations] == [1]
    cited = result.citations[0]
    assert cited.chunk_id == result.retrieved[0].id
    assert cited.chunk_id in {h.id for h in result.retrieved}
    assert result.warnings == []
    # The prompt numbers every retrieved passage.
    prompt = llm.calls[0][1][1]
    assert "[1] " in prompt and "[3] " in prompt
    assert result.trace["llm"]["usage"]["total_tokens"] == 15


def test_invalid_citations_removed_and_warned(fake_store, fake_embedder):
    store = loaded_store(fake_store, fake_embedder)
    result, _ = run_ask(store, fake_embedder, "GRACE uses Cora [1][7]. It also masks features.")
    assert result.answer.startswith("GRACE uses Cora [1].")
    assert any("do not exist" in w for w in result.warnings)
    assert any("no citation" in w for w in result.warnings)


def test_refusal(fake_store, fake_embedder):
    store = loaded_store(fake_store, fake_embedder)
    result, _ = run_ask(store, fake_embedder, NOT_SUPPORTED)
    assert result.refused
    assert result.citations == []
    assert result.retrieved  # closest passages are still reported


def test_refusal_with_explanation(fake_store, fake_embedder):
    store = loaded_store(fake_store, fake_embedder)
    result, _ = run_ask(store, fake_embedder, f"{NOT_SUPPORTED}\n\nThe passages do not say.")
    assert result.refused
    result, _ = run_ask(store, fake_embedder, f"GRACE is not {NOT_SUPPORTED} here [1].")
    assert not result.refused


def test_empty_index_refuses_without_llm_call(fake_store, fake_embedder):
    result, llm = run_ask(fake_store, fake_embedder, "should not be used")
    assert result.refused
    assert llm.calls == []


def test_check_citations_parses_lists():
    check = check_citations("A is true [1, 2]. B is true [2]. C [3].", num_passages=2)
    assert check.answer == "A is true [1][2]. B is true [2]. C ."
    assert check.cited == [1, 2]
    assert check.invalid == [3]


def test_check_citations_removes_non_passage_markers():
    answer = "Datasets:\n- Cora [1]\n- Wiki-CS [Graph facts]\nSee [the docs](http://x)."
    check = check_citations(answer, num_passages=2)
    assert check.non_passage == ["[Graph facts]"]
    assert check.answer == "Datasets:\n- Cora [1]\n- Wiki-CS\nSee [the docs](http://x)."
    assert check.cited == [1]


def test_format_evidence_numbers_passages(fake_store, fake_embedder):
    store = loaded_store(fake_store, fake_embedder)
    hits = store.vector_search(fake_embedder.embed_query("GRACE"), 2)
    text = format_evidence(hits)
    assert text.startswith("[1] Paper ")
    assert "\n\n[2] " in text


class RecordingClient:
    def __init__(self):
        self.batches = []

    def embed_documents(self, texts):
        self.batches.append(texts)
        return [[0.0] * 4 for _ in texts]

    def embed_query(self, text):
        self.batches.append([text])
        return [0.0] * 4


def test_embedder_applies_prefixes_and_batches():
    client = RecordingClient()
    emb = LangChainEmbedder(client, "nomic-embed-text", "ollama/nomic-embed-text")
    emb.embed_documents([f"t{i}" for i in range(40)])
    assert [len(b) for b in client.batches] == [32, 8]
    assert client.batches[0][0] == "search_document: t0"
    emb.embed_query("q")
    assert client.batches[-1] == ["search_query: q"]
    assert emb.dimension() == 4


def test_embedder_without_known_prefix():
    client = RecordingClient()
    LangChainEmbedder(client, "other-model", "ollama/other-model").embed_query("q")
    assert client.batches == [["q"]]
