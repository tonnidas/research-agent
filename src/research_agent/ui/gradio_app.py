"""Gradio graph explorer: find an entity, see its neighborhood, read an edge's evidence.

Calls the local API, like the Streamlit app's Explore page.
"""

from __future__ import annotations

import html

import gradio as gr

from research_agent.explore import neighborhood_from_dict, to_html
from research_agent.ui.client import ApiClient, ApiError

# Passages shown per edge, as on the Streamlit Explore page.
EVIDENCE_PER_EDGE = 3


def graph_frame(doc: str) -> str:
    """The pyvis page in an iframe: gr.HTML does not run the page's own scripts."""
    return (
        f'<iframe srcdoc="{html.escape(doc, quote=True)}" '
        'style="width:100%;height:620px;border:0"></iframe>'
    )


def explore(api: ApiClient, name: str, hops: int):
    """(heading, graph HTML, edge choices, edges) for an entity name."""
    name = (name or "").strip()
    empty = gr.update(choices=[], value=None)
    if not name:
        return "", "", empty, {}
    try:
        found = api.search_entities(name)
        entity = found["match"]
        if entity is None:
            names = ", ".join(e["name"] for e in found["others"]) or "none"
            return f"No entity named {name!r}. Close matches: {names}", "", empty, {}
        nb = neighborhood_from_dict(api.neighborhood(entity["id"], entity["label"], int(hops)))
    except ApiError as e:
        return f"Error: {e}", "", empty, {}
    edges = {
        f"{nb.nodes[e.start]['name']} -{e.type}-> {nb.nodes[e.end]['name']}": e.chunk_ids
        for e in nb.edges
    }
    heading = (
        f"### {entity['name']} ({entity['label']})\n\n{len(nb.nodes)} nodes, {len(nb.edges)} edges"
    )
    first = next(iter(edges), None)
    return heading, graph_frame(to_html(nb)), gr.update(choices=list(edges), value=first), edges


def evidence(api: ApiClient, edge: str | None, edges: dict) -> str:
    """Markdown with the passages that state one edge."""
    if not edge or edge not in edges:
        return ""
    parts = []
    for cid in edges[edge][:EVIDENCE_PER_EDGE]:
        try:
            chunk = api.chunk(cid)
        except ApiError as e:
            parts.append(f"{cid}: {e}")
            continue
        parts.append(
            f"**{chunk['paper_title']} | p. {chunk['page_start']}** ({cid})\n\n{chunk['text']}"
        )
    return "\n\n---\n\n".join(parts)


def build(api: ApiClient) -> gr.Blocks:
    with gr.Blocks(title="research_agent", analytics_enabled=False) as demo:
        gr.Markdown("## research_agent\nExplore the knowledge graph built from the papers.")
        with gr.Row():
            name = gr.Textbox(label="Entity", placeholder="GRACE, Cora, GCN, ...", scale=3)
            hops = gr.Slider(1, 3, value=1, step=1, label="Hops", scale=1)
        heading = gr.Markdown()
        graph = gr.HTML()
        edges = gr.State({})
        edge = gr.Dropdown(choices=[], label="Read the evidence for an edge")
        passages = gr.Markdown()

        def show(n, h):
            return explore(api, n, h)

        name.submit(show, [name, hops], [heading, graph, edge, edges])
        hops.release(show, [name, hops], [heading, graph, edge, edges])
        edge.change(lambda e, es: evidence(api, e, es), [edge, edges], passages)
    return demo


def main(api_url: str, port: int) -> None:
    # Loopback only and no public share link: the API behind this has no login.
    build(ApiClient(api_url)).launch(server_name="127.0.0.1", server_port=port, share=False)
