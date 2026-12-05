"""Anthropic citation-location dicts <-> internal ``Citation``.

Shared by the Anthropic input adapter (``core/adapters/``) and the Bedrock InvokeModel
provider, which speaks the same Messages body upstream. Plain dicts, no framework or
wire-schema dependency, so a provider can use it without importing from an input adapter.
"""

from __future__ import annotations

from typing import Any

from ttllm.core.model import Citation

_WIRE_CITATION_KIND = {
    "char_location": "char",
    "page_location": "page",
    "content_block_location": "chunk",
    "search_result_location": "search_result",
    "web_search_result_location": "web",
}
_INDEX_FIELDS = {
    "char": ("start_char_index", "end_char_index"),
    "page": ("start_page_number", "end_page_number"),
    "chunk": ("start_block_index", "end_block_index"),
    "search_result": ("start_block_index", "end_block_index"),
}


def citation_from_wire(c: dict[str, Any]) -> Citation | None:
    """Anthropic citation-location dict -> internal ``Citation`` (``None`` if unknown type)."""
    kind = _WIRE_CITATION_KIND.get(c.get("type", ""))
    if kind is None:
        return None
    start_key, end_key = _INDEX_FIELDS.get(kind, ("", ""))
    return Citation(
        kind=kind,
        cited_text=c.get("cited_text", ""),
        document_index=c.get("document_index"),
        document_title=c.get("document_title"),
        search_result_index=c.get("search_result_index"),
        start=c.get(start_key),
        end=c.get(end_key),
        source=c.get("source"),
        title=c.get("title"),
        url=c.get("url"),
    )


def citation_to_wire(c: Citation) -> dict[str, Any]:
    """Internal ``Citation`` -> Anthropic citation-location dict."""
    if c.kind == "web":
        return {"type": "web_search_result_location", "cited_text": c.cited_text,
                "url": c.url or "", "title": c.title, "encrypted_index": ""}
    start_key, end_key = _INDEX_FIELDS[c.kind]
    out: dict[str, Any] = {"cited_text": c.cited_text}
    if c.kind == "search_result":
        out.update(type="search_result_location", search_result_index=c.search_result_index or 0,
                   source=c.source or "", title=c.title)
    else:
        out.update(type={"char": "char_location", "page": "page_location",
                         "chunk": "content_block_location"}[c.kind],
                   document_index=c.document_index or 0, document_title=c.document_title)
    out[start_key] = c.start or 0
    out[end_key] = c.end or 0
    return out
