"""Citation edges within the corpus (from OpenAlex referenced_works). Existing semantic labels are preserved."""

from __future__ import annotations

from ..models import Edge
from ..store import CorpusStore


def build_edges(store: CorpusStore) -> list[Edge]:
    """citing -> cited. Edges come from OpenAlex referenced_works; also fills in each node's external citation counts."""
    old = {(e.source, e.target): e for e in store.corpus.edges}
    edges: list[Edge] = []
    indeg: dict[str, int] = {}
    for p in store.papers:
        refs = {store.canonical_id(r) for r in p.referenced_works} - {p.id}
        internal = sorted(r for r in refs if r in store)
        p.external_refs_count = len(refs) - len(internal)
        original = [(v.id, r) for v in p.versions for r in v.referenced_works]
        covered = {r for _, r in original}
        original += [(p.id, r) for r in p.referenced_works if r not in covered]
        for r in internal:
            prev = old.get((p.id, r))
            raw = list(dict.fromkeys(pair for pair in original if store.canonical_id(pair[1]) == r))
            mapped = any(pair != (p.id, r) for pair in raw)
            edges.append(Edge(source=p.id, target=r, relation=prev.relation if prev else None,
                              provenance="openalex_version_mapped" if mapped else "openalex", record_pairs=raw))
            indeg[r] = indeg.get(r, 0) + 1
    for p in store.papers:
        p.external_cited_by = max(0, (p.cited_by_count or 0) - indeg.get(p.id, 0))
    return edges
