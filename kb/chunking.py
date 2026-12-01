"""Part 2a — Chunking.

Two strategies so you can *measure* the difference in the benchmark:

  fixed    - sliding window of N characters (the naive baseline, provided)
  heading  - one chunk per markdown section, prefixed with a breadcrumb
             "Page title > H2 > H3" so a chunk still makes sense out of context (you write it)

Every chunk is a dict:
    {"id": "graph-nexus-features-pdf-export#3", "slug": ..., "title": ..., "section": ...,
     "breadcrumb": "PDF Export > Dependencies", "text": "PDF Export > Dependencies\n\nNone. ..."}
"""
from __future__ import annotations

import re

from .crawl import load_pages

_HEADING = re.compile(r"^(#{1,6})\s+(.*)$")
_FENCE = re.compile(r"^```")


def fixed_chunks(page: dict, size: int = 1200, overlap: int = 200) -> list[dict]:
    """Naive baseline: cut the page body every `size` characters with `overlap`."""
    body = page["markdown"]
    out, start, i = [], 0, 0
    while start < len(body):
        text = body[start:start + size]
        out.append(_chunk(page, i, page["title"], text))
        i += 1
        start += size - overlap
    return out


def heading_chunks(page: dict, max_chars: int = 2000) -> list[dict]:
    """One chunk per section, text prefixed with its breadcrumb.

    Rules:
      * A heading line (`## Foo`) starts a new section. Lines inside ``` code fences are
        never headings (code comments often start with '#').
      * The breadcrumb is the page title followed by the *current* H2/H3/... path, e.g.
        "Combos > Arrangements > Lens". The H1 is the page title, do not repeat it.
      * Skip sections whose body (without the breadcrumb) is empty.
      * If a section is longer than `max_chars`, split it on blank lines into pieces of at
        most ~max_chars, each piece keeping the same breadcrumb.
      * Chunk text = breadcrumb + "\\n\\n" + body. Use _chunk() to build the dict.
    """
    # Part 2 — TODO: walk the lines, track the heading path, flush a chunk per section
    page_title = page.get("title", "")
    text = page.get("markdown", "")

    path: list[tuple[int, str]] = []  # chỉ lưu (level, heading_title) với level >= 2
    buf: list[str] = []
    chunks: list[dict] = []
    in_code = False

    def emit_body_pieces(breadcrumb: str, body: str) -> None:
        if len(body) <= max_chars:
            chunks.append(
                _chunk(page, len(chunks), breadcrumb, f"{breadcrumb}\n\n{body}")
            )
            return

        # Chia theo đoạn (cách nhau bởi dòng trống) để giữ từng mảnh ~max_chars
        blocks = body.split("\n\n")
        current_blocks: list[str] = []
        current_len = 0

        for block in blocks:
            block_stripped = block.strip()
            if not block_stripped:
                continue

            added_len = (
                len(block_stripped)
                if not current_blocks
                else len(block_stripped) + 2
            )
            if current_blocks and current_len + added_len > max_chars:
                piece_body = "\n\n".join(current_blocks)
                chunks.append(
                    _chunk(
                        page, len(chunks), breadcrumb, f"{breadcrumb}\n\n{piece_body}"
                    )
                )
                current_blocks = [block_stripped]
                current_len = len(block_stripped)
            else:
                current_blocks.append(block_stripped)
                current_len += added_len

        if current_blocks:
            piece_body = "\n\n".join(current_blocks)
            chunks.append(
                _chunk(
                    page, len(chunks), breadcrumb, f"{breadcrumb}\n\n{piece_body}"
                )
            )

    def flush() -> None:
        body = "\n".join(buf).strip()
        buf.clear()
        if not body:
            return
        parts = [page_title] + [h for _, h in path]
        breadcrumb = " > ".join(p for p in parts if p)
        emit_body_pieces(breadcrumb, body)

    for line in text.splitlines():
        stripped = line.lstrip()
        if stripped.startswith("```"):
            in_code = not in_code
            buf.append(line)
            continue

        if not in_code:
            m = _HEADING.match(line)
            if m:
                flush()
                hashes, heading_text = m.groups()[0], m.groups()[-1]
                level = len(hashes)
                if level == 1:
                    path.clear()
                else:
                    while path and path[-1][0] >= level:
                        path.pop()
                    path.append((level, heading_text.strip()))
                continue

        buf.append(line)

    flush()
    return chunks

        


def _chunk(page: dict, i: int, breadcrumb: str, text: str) -> dict:
    return {"id": f"{page['slug']}#{i}", "slug": page["slug"], "title": page["title"],
            "section": page.get("section", ""), "breadcrumb": breadcrumb, "text": text}


def build_chunks(strategy: str = "heading", pages: list[dict] | None = None) -> list[dict]:
    pages = pages if pages is not None else load_pages()
    fn = heading_chunks if strategy == "heading" else fixed_chunks
    return [c for p in pages for c in fn(p)]


if __name__ == "__main__":
    for strategy in ("fixed", "heading"):
        chunks = build_chunks(strategy)
        sizes = sorted(len(c["text"]) for c in chunks)
        print(f"{strategy:8s} {len(chunks):5d} chunks, median {sizes[len(sizes) // 2]} chars, max {sizes[-1]}")
    sample = [c for c in build_chunks("heading") if c["slug"].endswith("pdf-export")][:3]
    for c in sample:
        print("\n---", c["id"], "|", c["breadcrumb"], "\n", c["text"][:300])
