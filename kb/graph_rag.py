"""Part 6 — GraphRAG: answer by walking the knowledge graph, not by ranking chunks.

    seeds     entities/symbols named in the question  +  pages BM25 likes best
    expand    breadth-first walk up to `hops`, skipping structural edges and hub nodes
    textualize  typed facts  "head -[REL]-> tail  (source; evidence)"  + best chunk per reached page

Global/community summaries (Edge et al., 2024) are a stretch goal; this is the *local* variant.

    python -m kb.graph_rag "Can I use the 3D view together with map mode?"
    python -m kb.graph_rag --related "map mode"
"""
from __future__ import annotations

import argparse
import re
import weakref
from collections import Counter, deque
from functools import lru_cache
from itertools import chain

from . import llm
from .flat_rag import generate
from .graph_build import canon, load
from .retriever import get_retriever, tokenize

SKIP_RELATIONS = {"IN_SECTION", "NEXT", "MEMBER_OF"}   # structural: they connect everything to everything
HUB_DEGREE = 40                                        # do not expand *through* nodes busier than this
MAX_FACTS = 40
MAX_PAGES = 6


@lru_cache(maxsize=1)
def graph():
    return load()


def _label(g, n: str) -> str:
    return g.nodes[n].get("label", n)


# --------------------------------------------------------------------------- seeds
# Keyed by the graph object itself (weakly), not id(g): ids can be reused after a graph is freed.
_SEED_LABEL_CACHE: "weakref.WeakKeyDictionary" = weakref.WeakKeyDictionary()


def _get_candidate_labels(g) -> list[tuple[str, str]]:
    cached = _SEED_LABEL_CACHE.get(g)
    if cached is not None:
        return cached

    candidates: list[tuple[str, str]] = []
    for node_id, attrs in g.nodes(data=True):
        node_str = str(node_id)
        node_type = attrs.get("type", "")
        if not (
            node_str.startswith(("sym:", "ent:"))
            or node_type in {"Symbol", "Entity"}
        ):
            continue

        raw_label = attrs.get("label") or node_str.split(":", 1)[-1]
        c_label = canon(str(raw_label)).strip()
        if not c_label:
            continue

        # Nhãn một từ phải dài >= 4 ký tự để tránh nhiễu
        if " " not in c_label and len(c_label) < 4:
            continue

        candidates.append((c_label, node_str))

    # Nhãn dài (cụ thể hơn) đứng trước
    candidates.sort(key=lambda item: len(item[0]), reverse=True)
    _SEED_LABEL_CACHE[g] = candidates
    return candidates


def seeds(question: str, g=None, k_pages: int = 3) -> list[str]:
    """Return seed node ids for the question, most specific first, no duplicates:
      1. every Symbol / Entity node whose canonical label occurs in the question
         (match whole words; for single-word labels require length >= 4 to avoid noise),
      2. the pages of the top-`k_pages` BM25 chunks for the question ("page:<slug>").
    """
    if g is None:
        g = graph()

    result: list[str] = []
    seen: set[str] = set()

    def _add_seed(node_id: str) -> None:
        if node_id in g and node_id not in seen:
            seen.add(node_id)
            result.append(node_id)

    c_question = canon(question or "")
    if c_question:
        # Labels come longest first. Once a label matches, blank out that span so a shorter label
        # inside it ("mode" inside "map mode") is not seeded too. Nodes sharing the exact same
        # label are all kept (matched_labels).
        remaining = c_question
        matched_labels: set[str] = set()
        for c_label, node_id in _get_candidate_labels(g):
            if c_label in matched_labels:
                _add_seed(node_id)
                continue
            pattern = rf"\b{re.escape(c_label)}\b"
            if re.search(pattern, remaining):
                matched_labels.add(c_label)
                _add_seed(node_id)
                remaining = re.sub(pattern, " ", remaining)

    hits = get_retriever().search(question, k_pages) or []
    for hit in hits:
        slug = hit.get("slug") if isinstance(hit, dict) else getattr(hit, "slug", "")
        if slug:
            _add_seed(f"page:{slug}")

    return result


# --------------------------------------------------------------------------- expand
def expand(g, start: list[str], hops: int = 2) -> tuple[set[str], list[tuple]]:
    """Breadth-first walk from the seeds over edges in BOTH directions (g.out_edges and
    g.in_edges), up to `hops` steps. Ignore edges whose relation is in SKIP_RELATIONS.
    A node with total degree > HUB_DEGREE may be reached but is not expanded further
    (seeds are always expanded). Returns (visited nodes, list of traversed edges as
    (u, v, data) tuples, each edge once)."""
    ordered_seeds = [node for node in dict.fromkeys(start) if node in g]  # keep seed order, no dups
    seed_set = set(ordered_seeds)
    visited: set[str] = set(seed_set)
    seen_edge_keys: set[tuple] = set()
    traversed_edges: list[tuple] = []

    queue: deque[tuple[str, int]] = deque((node, 0) for node in ordered_seeds)

    while queue:
        node, depth = queue.popleft()
        if depth >= hops:
            continue

        if node not in seed_set and g.degree(node) > HUB_DEGREE:
            continue

        for u, v, key, data in chain(g.out_edges(node, keys=True, data=True),
                                     g.in_edges(node, keys=True, data=True)):
            if data.get("relation") in SKIP_RELATIONS:
                continue

            edge_key = (u, v, key)
            if edge_key not in seen_edge_keys:
                seen_edge_keys.add(edge_key)
                traversed_edges.append((u, v, data))

            neighbor = v if u == node else u
            if neighbor not in visited:
                visited.add(neighbor)
                queue.append((neighbor, depth + 1))

    return visited, traversed_edges


# --------------------------------------------------------------------------- textualize
def _edge_score(d: dict, question_tokens: set[str], g, u, v) -> float:
    """Prefer semantic (llm) edges and edges whose endpoints share words with the question."""
    words = set(tokenize(_label(g, u) + " " + _label(g, v)))
    return {"llm": 3.0, "derived": 1.0}.get(d.get("layer"), 0.5) + len(words & question_tokens)


ALLOWED_FACT_RELATIONS = {"RELATED", "LINKS_TO", "MENTIONS"}


def _page_slug_from_node(node_id: str) -> str:
    node_str = str(node_id)
    if node_str.startswith("page:"):
        return node_str.split(":", 1)[1]
    return ""


def textualize(g, question: str, nodes: set[str], edges: list[tuple]) -> tuple[str, list[str]]:
    """Turn the subgraph into LLM context. Returns (context text, page slugs used).

    * Facts: keep llm-layer and RELATED/LINKS_TO/MENTIONS edges, rank them with _edge_score,
      keep the top MAX_FACTS, one line each:
          Chart.layout -[REQUIRES]-> chart.load   [graph-nexus-api-chart-layout] "evidence..."
      (llm edges carry an evidence quote; other edges just the source slug).
    * Passages: for the reached pages (page:<slug> nodes), rank them by how many kept facts
      cite them, keep MAX_PAGES, and add the best BM25 chunk *from that page* for the question.
      Format passages as "[slug] text" so generate() can cite them.
    """
    filtered_edges: list[tuple[str, str, dict]] = []
    for u, v, data in edges:
        if not isinstance(data, dict):
            continue
        layer = data.get("layer", "")
        rel = data.get("relation", "")
        if layer == "llm" or rel in ALLOWED_FACT_RELATIONS:
            filtered_edges.append((u, v, data))

    question_tokens = set(tokenize(question or ""))
    ranked_edges = sorted(
        filtered_edges,
        key=lambda item: _edge_score(item[2], question_tokens, g, item[0], item[1]),
        reverse=True,
    )[:MAX_FACTS]

    fact_lines: list[str] = []
    page_cite_counts: Counter[str] = Counter()

    reached_pages: set[str] = {
        slug for n in nodes if (slug := _page_slug_from_node(n))
    }

    for u, v, data in ranked_edges:
        rel = str(data.get("relation", "")).strip()
        layer = data.get("layer", "")
        source = str(data.get("source", "")).strip()
        evidence = str(data.get("evidence", "")).strip()

        u_lbl = _label(g,u)
        v_lbl = _label(g,v)

        if layer == "llm":
            ev_part = f' "{evidence}"' if evidence else ""
            fact_lines.append(f"{u_lbl} -[{rel}]-> {v_lbl}   [{source}]{ev_part}")
        else:
            fact_lines.append(f"{u_lbl} -[{rel}]-> {v_lbl}   [{source}]")

        # Đếm số lần trang được fact trích dẫn
        if rel == "RELATED":
            for endpoint in (u, v):
                ep_slug = _page_slug_from_node(endpoint)
                if ep_slug:
                    page_cite_counts[ep_slug] += 1
        else:
            if source and source != "derived":
                page_cite_counts[source] += 1
            for endpoint in (u, v):
                ep_slug = _page_slug_from_node(endpoint)
                if ep_slug and ep_slug != source:
                    page_cite_counts[ep_slug] += 1

    # Xếp hạng các trang (ưu tiên trang đã chạm tới trong subgraph) theo số fact trích dẫn
    candidate_pages = reached_pages | set(page_cite_counts.keys())
    ranked_pages = sorted(
        candidate_pages,
        key=lambda slug: (page_cite_counts[slug], slug in reached_pages),
        reverse=True,
    )[:MAX_PAGES]

    retriever = get_retriever()
    q_tokens = tokenize(question or "")
    scores = retriever.bm25.scores(q_tokens) if getattr(retriever, "bm25", None) else []

    best_chunk_by_slug: dict[str, tuple[float, str]] = {}
    chunks = getattr(retriever, "chunks", []) or []
    for idx, chunk in enumerate(chunks):
        slug = chunk.get("slug") if isinstance(chunk, dict) else getattr(chunk, "slug", "")
        text = chunk.get("text") if isinstance(chunk, dict) else getattr(chunk, "text", "")
        if not slug or slug not in ranked_pages or not text:
            continue
        score = float(scores[idx]) if idx < len(scores) else 0.0
        prev = best_chunk_by_slug.get(slug)
        if prev is None or score > prev[0]:
            best_chunk_by_slug[slug] = (score, str(text).strip())

    passage_lines: list[str] = []
    used_slugs: list[str] = []
    for slug in ranked_pages:
        if slug in best_chunk_by_slug:
            _, chunk_text = best_chunk_by_slug[slug]
            passage_lines.append(f"[{slug}] {chunk_text}")
            used_slugs.append(slug)

    sections: list[str] = []
    if fact_lines:
        sections.append("Facts:\n" + "\n".join(f"- {line}" for line in fact_lines))
    if passage_lines:
        sections.append("Passages:\n" + "\n".join(passage_lines))

    context_text = "\n\n".join(sections)
    return context_text, used_slugs


# --------------------------------------------------------------------------- answer
def answer(question: str, hops: int = 2, hybrid: bool = False) -> dict:
    """GraphRAG answer. hybrid=True also appends the flat-RAG top-4 chunks (graph + text)."""
    g = graph()
    start = seeds(question, g)
    nodes, edges = expand(g, start, hops)
    context, pages = textualize(g, question, nodes, edges)
    if hybrid:
        extra = [c for c in get_retriever().search(question, 4) if c["slug"] not in pages]
        context += "\n\n" + "\n\n".join(f"[{c['slug']}] {c['text']}" for c in extra)
        pages += list(dict.fromkeys(c["slug"] for c in extra))
    return {"answer": generate(question, context), "pages": pages, "seeds": start[:10],
            "subgraph": {"nodes": len(nodes), "edges": len(edges)},
            "context_tokens": llm.approx_tokens(context)}


def related(entity: str, g=None) -> list[str]:
    """Every semantic (llm-layer) edge touching an entity, for exploration in class."""
    g = g or graph()
    key = canon(entity)
    nodes = [n for n, d in g.nodes(data=True) if canon(d.get("label", "")) == key]
    out = []
    for n in nodes:
        for u, v, d in list(g.out_edges(n, data=True)) + list(g.in_edges(n, data=True)):
            if d.get("layer") == "llm":
                out.append(f"{_label(g, u)} -[{d['relation']}]-> {_label(g, v)}  [{d['source']}]")
    return sorted(set(out))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("question", nargs="*")
    ap.add_argument("--related")
    ap.add_argument("--hybrid", action="store_true")
    args = ap.parse_args()
    if args.related:
        print("\n".join(related(args.related)) or "(no semantic edges: did you build with the LLM layer?)")
    else:
        q = " ".join(args.question) or "Can I use the 3D view together with map mode?"
        out = answer(q, hybrid=args.hybrid)
        print(out["answer"], "\n\npages:", ", ".join(out["pages"]))
        print("seeds:", out["seeds"], "| subgraph:", out["subgraph"])
