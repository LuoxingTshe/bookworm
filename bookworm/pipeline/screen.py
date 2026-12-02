"""BM25 ranking used to pick which abstracts are sent to the LLM claim judge."""

from __future__ import annotations

import re

from rank_bm25 import BM25Okapi

from ..models import Paper

_TOKEN = re.compile(r"[a-z0-9]+|[一-鿿]")
_STOP = set("a an the of in on for and or to with by from as at is are be this that we our using via based".split())


def tokenize(text: str) -> list[str]:
    return [t for t in _TOKEN.findall(text.lower()) if t not in _STOP]


def bm25_scores(query_tokens: list[str], papers: list[Paper]) -> list[float]:
    if not papers:
        return []
    docs = [tokenize(p.text) or ["_empty_"] for p in papers]
    return list(BM25Okapi(docs).get_scores(query_tokens))
