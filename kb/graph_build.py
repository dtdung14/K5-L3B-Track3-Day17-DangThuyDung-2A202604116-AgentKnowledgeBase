"""Part 5 — Build a knowledge graph in three layers.

  (a) deterministic  free, exact, from crawl metadata (no LLM):
        Page -IN_SECTION-> Section        Page -NEXT-> Page        Page -LINKS_TO-> Page
        Page -MENTIONS-> Symbol           Symbol -MEMBER_OF-> Object (Chart.load -> Chart)
  (b) llm            ontology-constrained triple extraction, one call per page (strong model):
        only ENTITY_TYPES and RELATIONS below are accepted; every triple must carry an evidence
        quote that really occurs in the page (cheap anti-hallucination check)
  (c) derived        computed from (a)+(b): Entity -MENTIONED_IN-> Page, Page -RELATED-> Page
  (stretch) similar  Entity -SIMILAR_TO-> Entity of the same type that co-occur on the same pages

    python -m kb.graph_build --no-llm      # layer (a) only, instant
    python -m kb.graph_build               # all layers (~110 strong calls, cached)

Outputs: out/graph.json (node-link), out/graph.graphml (Gephi/yEd), out/triples.jsonl.
"""
from __future__ import annotations

import argparse
import json
import re
import threading
from collections import Counter, defaultdict

import networkx as nx

from . import config, llm
from .crawl import load_pages

ENTITY_TYPES = ["Feature", "Method", "Option", "Event", "Library", "Mode", "Component", "Value"]
RELATIONS = {
    "REQUIRES": "X needs Y to work (dependency, prerequisite, call order)",
    "CONFIGURED_BY": "X is controlled or enabled by option/method Y",
    "DEFAULT_IS": "the default value or behaviour of X is Y",
    "ALTERNATIVE_TO": "Y can be used instead of X",
    "REPLACED_BY": "X was removed or deprecated and Y replaces it",
    "INCOMPATIBLE_WITH": "X does not work together with Y, or is ignored while Y is active",
    "IGNORES": "X does not take Y into account",
    "PART_OF": "X is a sub-feature or component of Y",
}
TRIPLE_FILE = config.OUT / "triples.jsonl"

EXTRACT_SYSTEM = f"""You extract a knowledge graph from one page of the Graph Nexus JavaScript SDK docs.
Allowed entity types: {", ".join(ENTITY_TYPES)}.
Allowed relations (use ONLY these):
{chr(10).join(f"- {r}: {d}" for r, d in RELATIONS.items())}
Reply with a JSON array and nothing else. Each item:
{{"head": "...", "head_type": "...", "relation": "...", "tail": "...", "tail_type": "...",
  "evidence": "<verbatim quote from the page, at most 25 words>"}}
Rules: at most 12 triples, most important first. Use canonical names: API calls as written in the
docs without parentheses (chart.layout, GraphNexus.mode), options by name (selfLinks), features by
their page name (map mode, 3D view, PDF export). Skip anything not stated on the page."""


# -------------------------------------------------------------------- helpers
def canon(name: str) -> str:
    """Normalise an entity name to a node id: 'Chart.layout()' -> 'chart.layout'."""
    name = re.sub(r"[`'\"]", "", name).strip()
    name = re.sub(r"\(.*?\)$", "", name).strip()
    return re.sub(r"\s+", " ", name).lower()


def evidence_ok(evidence: str, page_text: str, min_overlap: float = 0.7) -> bool:
    """True if the quote really comes from the page: exact substring (whitespace/case-insensitive)
    or at least `min_overlap` of its words appear in the page."""
    norm = lambda s: re.sub(r"\s+", " ", s.lower()).strip()
    ev, page = norm(evidence), norm(page_text)
    if len(ev) < 8:
        return False
    if ev in page:
        return True
    words = re.findall(r"[a-z0-9.]+", ev)
    page_words = set(re.findall(r"[a-z0-9.]+", page))
    return bool(words) and sum(w in page_words for w in words) / len(words) >= min_overlap


# ------------------------------------------------------------------ (a) layer
def deterministic_layer(g: nx.MultiDiGraph, pages: list[dict]) -> None:
    """Add Page, Section, Symbol and Object nodes and the five deterministic edge types.

    Node ids: "page:<slug>", "section:<name>", "sym:<Chart.load>", "obj:<Chart>".
    Node attributes: type (Page/Section/Symbol/Object), label; pages also get title and section.
    Edge attributes: relation, layer="deterministic", source=<page slug or "api">.
    Only add NEXT / LINKS_TO edges to pages that exist in `pages`.
    """
    # Part 5 — TODO: nodes + IN_SECTION, NEXT, LINKS_TO, MENTIONS, MEMBER_OF
    valid_slugs = {page["slug"] for page in pages if page.get("slug")}

    def add_edge(u: str, v: str, relation: str, source: str) -> None:
        g.add_edge(
            u,
            v,
            relation=relation,
            layer="deterministic",
            source=source,
        )

    for page in pages:
        slug = page["slug"]
        title = page.get("title", slug)
        section = page.get("section", "")

        page_node = f"page:{slug}"
        g.add_node(
            page_node,
            type="Page",
            label=title,
            title=title,
            section=section,
        )

        if section:
            sec_node = f"section:{section}"
            if not g.has_node(sec_node):
                g.add_node(sec_node, type="Section", label=section)
            add_edge(page_node, sec_node, "IN_SECTION", slug)

        next_slug = page.get("next") or ""
        if next_slug in valid_slugs:
            add_edge(page_node, f"page:{next_slug}", "NEXT", slug)

        for link_slug in page.get("links") or []:
            if link_slug in valid_slugs:
                add_edge(page_node, f"page:{link_slug}", "LINKS_TO", slug)

        for sym in page.get("symbols") or []:
            if not sym:
                continue
            sym_str = str(sym)
            sym_node = f"sym:{sym_str}"
            is_new_sym = not g.has_node(sym_node)
            if is_new_sym:
                g.add_node(sym_node, type="Symbol", label=sym_str)

            add_edge(page_node, sym_node, "MENTIONS", slug)

            if "." in sym_str:
                obj_name = sym_str.split(".", 1)[0]
                if obj_name:
                    obj_node = f"obj:{obj_name}"
                    if not g.has_node(obj_node):
                        g.add_node(obj_node, type="Object", label=obj_name)
                    if is_new_sym:
                        add_edge(sym_node, obj_node, "MEMBER_OF", "api")


# ------------------------------------------------------------------ (b) layer
_STATS_LOCK = threading.Lock()
TRIPLE_STATS: Counter[str] = Counter()


def _record_stat(key: str) -> None:
    with _STATS_LOCK:
        TRIPLE_STATS[key] += 1


def extract_triples(page: dict) -> list[dict]:
    """Call the strong model with EXTRACT_SYSTEM on one page and return only VALID triples:
    relation in RELATIONS, non-empty head/tail, evidence_ok(...) True. Unknown types become
    "Feature". Add "source": page slug to every triple."""
    # Part 5 — TODO: prompt, parse a JSON array, validate against the ontology + evidence
    title = page.get("title", "")
    slug = page.get("slug", "")
    markdown = page.get("markdown", "")[:7000]

    prompt = (
        f"Title: {title}\n"
        f"Slug: {slug}\n\n"
        f"Markdown:\n{markdown}"
    )

    raw = llm.chat(
        prompt,
        system=EXTRACT_SYSTEM,
        tier="strong",
        max_tokens=1800,
    )

    parsed = llm.parse_json(raw, default=None)  # None (not []) so a prose reply is counted below
    if not isinstance(parsed, list):
        _record_stat("unparseable_page")
        return []

    cleaned: list[dict] = []
    for item in parsed:
        if not isinstance(item, dict):
            _record_stat("malformed")
            continue

        head = str(item.get("head") or "").strip()
        relation = str(item.get("relation") or "").strip()
        tail = str(item.get("tail") or "").strip()
        evidence = str(item.get("evidence") or "").strip()

        if not head or not tail:
            _record_stat("empty_entity")
            continue

        if relation not in RELATIONS:
            _record_stat("ontology")
            continue

        if not evidence_ok(evidence, page.get("markdown", "")):
            _record_stat("evidence")
            continue

        head_type = str(item.get("head_type") or "").strip()
        tail_type = str(item.get("tail_type") or "").strip()
        if head_type not in ENTITY_TYPES:
            head_type = "Feature"
        if tail_type not in ENTITY_TYPES:
            tail_type = "Feature"

        cleaned.append({
            "head": head,
            "head_type": head_type,
            "relation": relation,
            "tail": tail,
            "tail_type": tail_type,
            "evidence": evidence,
            "source": slug,
        })
        _record_stat("kept")

    return cleaned


def llm_layer(g: nx.MultiDiGraph, pages: list[dict]) -> list[dict]:
    cached: dict[str, list] = {}
    if TRIPLE_FILE.exists():
        for line in TRIPLE_FILE.read_text().splitlines():
            row = json.loads(line)
            cached.setdefault(row["source"], []).append(row)
        done = set(json.loads((config.OUT / "triples_done.json").read_text())) \
            if (config.OUT / "triples_done.json").exists() else set(cached)
    else:
        done = set()
    todo = [p for p in pages if p["slug"] not in done]
    if todo:
        print(f"  extracting triples from {len(todo)} pages with {config.WORKERS} workers ...")
        with TRIPLE_FILE.open("a") as f:
            for page, triples in zip(todo, llm.imap(extract_triples, todo)):
                cached[page["slug"]] = triples
                done.add(page["slug"])
                for t in triples:
                    f.write(json.dumps(t, ensure_ascii=False) + "\n")
        (config.OUT / "triples_done.json").write_text(json.dumps(sorted(done)))
    symbols = {canon(d["label"]): n for n, d in g.nodes(data=True) if d.get("type") == "Symbol"}
    triples = [t for p in pages for t in cached.get(p["slug"], [])]
    for t in triples:
        ids = []
        for name, typ in ((t["head"], t["head_type"]), (t["tail"], t["tail_type"])):
            key = canon(name)
            node = symbols.get(key) or f"ent:{key}"     # reuse the API symbol node when names match
            if node not in g:
                g.add_node(node, type=typ, label=name)
            ids.append(node)
        g.add_edge(ids[0], ids[1], relation=t["relation"], layer="llm", source=t["source"], evidence=t["evidence"])
    return triples


# ------------------------------------------------------------------ (c) layer
def derived_layer(g: nx.MultiDiGraph, min_shared: int = 2) -> None:
    """Add computed edges:
      * Entity -MENTIONED_IN-> Page for every llm-layer edge (both endpoints -> page:<source>),
        once per (entity, page) pair.
      * Page -RELATED-> Page (both directions) when two pages share >= min_shared Symbol/Entity
        neighbours; attribute weight = number shared.
    Use layer="derived".
    """
    # Part 5 — TODO: MENTIONED_IN from llm edges, RELATED from shared neighbours
    seen_pairs: set[tuple[str, str]] = set()
    mentioned_in_edges: list[tuple[str, str, str]] = []

    for u, v, d in list(g.edges(data=True)):
        if d.get("layer") != "llm":
            continue
        source_slug = d.get("source")
        if not source_slug:
            continue
        page_node = f"page:{source_slug}"
        for endpoint in (u, v):
            pair = (endpoint, page_node)
            if pair not in seen_pairs:
                seen_pairs.add(pair)
                mentioned_in_edges.append((endpoint, page_node, source_slug))

    for src_node, page_node, source_slug in mentioned_in_edges:
        g.add_edge(
            src_node,
            page_node,
            relation="MENTIONED_IN",
            layer="derived",
            source=source_slug,
        )

    # (ii) RELATED: gom khái niệm từ MENTIONS (out_edges) và MENTIONED_IN (in_edges) cho từng page:
    page_nodes = sorted(n for n, attrs in g.nodes(data=True) if attrs.get("type") == "Page")
    concepts_by_page: dict[str, set[str]] = {}

    for p in page_nodes:
        concepts: set[str] = set()
        for _, target, d in g.out_edges(p, data=True):
            if d.get("relation") == "MENTIONS":
                concepts.add(target)
        for src, _, d in g.in_edges(p, data=True):
            if d.get("relation") == "MENTIONED_IN":
                concepts.add(src)
        concepts_by_page[p] = concepts

    n_pages = len(page_nodes)
    for i in range(n_pages):
        p_a = page_nodes[i]
        set_a = concepts_by_page[p_a]
        if not set_a:
            continue
        for j in range(i + 1, n_pages):
            p_b = page_nodes[j]
            set_b = concepts_by_page[p_b]
            shared_count = len(set_a & set_b)
            if shared_count >= min_shared:
                g.add_edge(
                    p_a,
                    p_b,
                    relation="RELATED",
                    layer="derived",
                    weight=shared_count,
                    source="derived",
                )
                g.add_edge(
                    p_b,
                    p_a,
                    relation="RELATED",
                    layer="derived",
                    weight=shared_count,
                    source="derived",
                )


# --------------------------------------------------------- stretch: similar layer
def similar_layer(g: nx.MultiDiGraph, min_jaccard: float = 0.5, min_pages: int = 3) -> int:
    """Stretch goal (not graded by tests): Entity -SIMILAR_TO-> Entity, both directions.

    Two Symbol/Entity nodes of the SAME type are similar when they appear on overlapping sets of
    pages: Jaccard(pages(a), pages(b)) >= min_jaccard, and each appears on >= min_pages pages.
    pages(x) = sources of MENTIONS edges into x  ∪  targets of MENTIONED_IN edges out of x.
    Edge attributes: relation="SIMILAR_TO", layer="similar", weight=round(jaccard, 2), source="similar".
    Returns the number of similar pairs (each pair adds two edges).
    Only runs with `python -m kb.graph_build --similar`, so the default graph stays unchanged.
    """
    # Part 5 — TODO: (stretch) Jaccard of the page sets of same-type concepts
    raise NotImplementedError("TODO(Part 5): (stretch) Jaccard of the page sets of same-type concepts")


# ------------------------------------------------------------------- build
def build(use_llm: bool = True, limit: int | None = None,
          similar: bool = False) -> tuple[nx.MultiDiGraph, dict]:
    pages = load_pages()[:limit] if limit else load_pages()
    g = nx.MultiDiGraph()
    llm.reset_usage()
    deterministic_layer(g, pages)
    if use_llm:
        llm_layer(g, pages)
    derived_layer(g)
    if similar:
        similar_layer(g)
    u = llm.reset_usage()
    save(g)
    stats = {"nodes": g.number_of_nodes(), "edges": g.number_of_edges(),
             "node_types": dict(Counter(d.get("type") for _, d in g.nodes(data=True)).most_common()),
             "relations": dict(Counter(d["relation"] for *_, d in g.edges(data=True)).most_common()),
             "calls": u.calls, "input_tokens": u.input_tokens, "output_tokens": u.output_tokens,
             "llm_seconds": round(u.seconds, 1), "cost_usd": round(u.cost_usd(), 4)}
    if use_llm:
        stats["triple_filter"] = _save_triple_stats()
    if use_llm and not limit:
        from .compile_wiki import _save_index_cost
        if not u.calls:                     # every triple came from out/triples.jsonl: keep the cost that
            prev = _load_index_costs().get("graph", {})          # was paid when they were extracted
            stats.update({k: prev[k] for k in ("calls", "input_tokens", "output_tokens", "llm_seconds", "cost_usd")
                          if k in prev})
        _save_index_cost("graph", stats)
    if limit:
        print(f"  WARNING: out/graph.json now holds only {len(pages)} pages (smoke test, cost not recorded). "
              "Run `python -m kb.graph_build` without --limit before graph_rag or the benchmark.")
    return g, stats


TRIPLE_STATS_FILE = config.OUT / "triple_stats.json"


def _save_triple_stats() -> dict:
    """Add this run's filter counts to out/triple_stats.json and return the running totals.

    extract_triples only runs for pages not yet in triples_done.json, and triples.jsonl keeps only
    the accepted triples, so rejection counts exist only at extraction time: persist them here.
    Delete this file together with triples.jsonl and triples_done.json to start counting afresh.
    """
    totals = Counter(json.loads(TRIPLE_STATS_FILE.read_text())) if TRIPLE_STATS_FILE.exists() else Counter()
    with _STATS_LOCK:
        totals.update(TRIPLE_STATS)
        TRIPLE_STATS.clear()
    TRIPLE_STATS_FILE.write_text(json.dumps(dict(totals), indent=2))
    checked = sum(v for k, v in totals.items() if k != "unparseable_page")
    if checked:
        print("  triple filter: " + ", ".join(f"{k}={v} ({v / checked:.0%})" for k, v in totals.most_common()
                                              if k != "unparseable_page")
              + (f"; unparseable pages={totals['unparseable_page']}" if totals["unparseable_page"] else ""))
    return dict(totals)


def _load_index_costs() -> dict:
    path = config.OUT / "index_costs.json"
    return json.loads(path.read_text()) if path.exists() else {}


# node-link JSON names the edge endpoints "source"/"target" by default, which would overwrite the
# edge attribute source=<page slug> on save and drop it on load. Store the endpoints under other keys.
_ENDPOINTS = {"source": "from", "target": "to"}


def save(g: nx.MultiDiGraph) -> None:
    data = nx.node_link_data(g, edges="edges", **_ENDPOINTS)
    (config.OUT / "graph.json").write_text(json.dumps(data, ensure_ascii=False))
    flat = nx.MultiDiGraph()
    for n, d in g.nodes(data=True):
        flat.add_node(n, **{k: str(v) for k, v in d.items()})
    for u, v, d in g.edges(data=True):
        flat.add_edge(u, v, **{k: str(v_) for k, v_ in d.items()})
    nx.write_graphml(flat, config.OUT / "graph.graphml")


def load() -> nx.MultiDiGraph:
    path = config.OUT / "graph.json"
    if not path.exists():
        raise SystemExit("out/graph.json missing: run `python -m kb.graph_build` first")
    data = json.loads(path.read_text())
    if data["edges"] and "from" not in data["edges"][0]:
        raise SystemExit("out/graph.json uses the old format, which lost each edge's source page: rerun "
                         "`python -m kb.graph_build` (extracted triples are cached, so no new LLM calls)")
    return nx.node_link_graph(data, directed=True, multigraph=True, edges="edges", **_ENDPOINTS)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-llm", action="store_true", help="deterministic + derived layers only")
    ap.add_argument("--limit", type=int)
    ap.add_argument("--similar", action="store_true", help="stretch: add SIMILAR_TO edges")
    args = ap.parse_args()
    _, stats = build(use_llm=not args.no_llm, limit=args.limit, similar=args.similar)
    print(json.dumps(stats, indent=2))
