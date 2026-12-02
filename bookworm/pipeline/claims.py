"""Claim-driven retrieval, Bookworm's only retrieval mode.

claim (+ preset stance) -> LLM keywords -> WoS + OpenAlex -> abstract-level judgement -> if nothing is citable for the
stance, the LLM revises the keywords using the stance and what earlier rounds found; after `max_rounds` rounds the
claim fails with NoCitableLiteratureError ("无法检索到可引用文献").

The LLM intervenes at three points only: deriving keywords, judging abstracts (stance-blind, so the judgement is not
biased towards the wanted answer), and revising keywords. The stance decides which verdicts count as citable:
support -> "supports", oppose -> "contradicts", neutral -> any verdict except "unrelated".
"""

from __future__ import annotations

import json
import re
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, fields
from typing import Callable, Literal

from ..errors import BudgetError, InputError, NoCitableLiteratureError, UpstreamError
from ..llm import prompts as P
from ..llm.deepseek import LLM
from ..models import (CITABLE_VERDICTS, STANCE_ALIASES, Claim, ClaimEvidence, ClaimKeywords, ClaimReport, ClaimRound,
                      KeywordFacet, Paper, Relevance, normalize_claims, parse_stance)
from ..sources.openalex import OpenAlexClient
from ..sources.wos import WosClient, WosError
from ..trace import NULL_TRACER, Tracer
from . import enrich, query, screen

Log = Callable[[str], None]
MAX_ROUNDS = 5


@dataclass
class ClaimParams:
    claims: list[Claim]
    stance: str = "support"  # default for claims that do not set their own stance
    prompt: str | None = None  # optional overall research context, recorded in the corpus
    years: tuple[int | None, int | None] = (None, None)
    source: Literal["auto", "wos", "openalex"] = "auto"
    max_rounds: int = MAX_ROUNDS
    per_query: int = 25  # results read per query and source in each round
    judge_max: int = 30  # abstracts sent to the LLM per round (BM25-ranked against the keywords)
    threshold: float = 6.0  # minimum evidence score for a stance-matching verdict to count
    max_per_claim: int = 10  # citable papers kept per claim, strongest first
    max_tokens: int = 100000

    def __post_init__(self):
        try:
            self.stance = parse_stance(self.stance) or "support"
            self.claims = normalize_claims(self.claims, self.stance)
        except ValueError as exc:
            raise InputError(str(exc)) from None
        if not self.claims:
            raise InputError("at least one claim is required")
        if self.source not in ("auto", "wos", "openalex"):
            raise InputError("source must be auto, wos or openalex")
        for name in ("max_rounds", "per_query", "judge_max", "max_per_claim", "max_tokens"):
            value = getattr(self, name)
            if not isinstance(value, int) or value < 1:
                raise InputError(f"{name} must be a positive integer")
        if self.max_rounds > 20:
            raise InputError("max_rounds must be at most 20")
        if not 0 <= self.threshold <= 10:
            raise InputError("threshold must be between 0 and 10")


# Presets; "standard" is the ClaimParams defaults.
CLAIM_TIERS: dict[str, dict] = {
    "quick": dict(per_query=20, judge_max=20, max_per_claim=5),
    "standard": {},
    "deep": dict(per_query=60, judge_max=50, max_per_claim=20),
}


def claim_params_for_tier(tier: str, claims: list, **overrides) -> ClaimParams:
    if tier not in CLAIM_TIERS:
        raise InputError(f"unknown tier {tier!r}; choose from {', '.join(CLAIM_TIERS)}")
    known = {f.name for f in fields(ClaimParams)}
    bad = set(overrides) - known
    if bad:
        raise InputError(f"unknown claim parameter(s): {', '.join(sorted(bad))}")
    return ClaimParams(claims=claims, **{**CLAIM_TIERS[tier], **{k: v for k, v in overrides.items() if v is not None}})


# ---------- structured claim text ----------
_BULLET = re.compile(r"^\s*(?:[-*+•]|\d+[.)、])\s+")
_ID_PREFIX = re.compile(r"^(?:\[([A-Za-z]{0,8}\d+[\w.-]*)\]|([A-Za-z]{0,8}\d+[\w.-]*)\s*[:：])\s*(.+)$")
_CONTEXT_PREFIX = re.compile(r"^(?:context|背景|上下文|语境)\s*[:：]\s*", re.I)
_STANCE_LINE = re.compile(r"^(?:stance|姿态|立场)\s*[:：]\s*(\S+)\s*$", re.I)
_STANCE_TAG = re.compile(r"\s*[\[【]\s*(" + "|".join(sorted(map(re.escape, STANCE_ALIASES), key=len, reverse=True))
                         + r")\s*[\]】]\s*", re.I)


def _take_stance(line: str) -> tuple[str, str | None]:
    """Remove [支持] / [反对] / [中立] (or English) tags from a claim line; returns (line, stance)."""
    found = {parse_stance(m.group(1)) for m in _STANCE_TAG.finditer(line)}
    if len(found) > 1:
        raise InputError(f"conflicting stance tags in claim line: {line}")
    return _STANCE_TAG.sub(" ", line).strip(), (found.pop() if found else None)


def parse_claims_text(text: str, default_stance: str | None = None) -> list[Claim]:
    """Read claims from structured text.

    JSON: a list of strings / {"id", "text", "context", "stance"} objects, or {"claims": [...], "stance": ...}.
    Text: one claim per line, optionally as a Markdown bullet or numbered item, with an id prefix ("C1: ...",
    "[C1] ...") and a stance tag anywhere in the line ([支持] / [反对] / [中立], [support] / [oppose] / [neutral]).
    Indented lines below a claim become its context, except "stance: …" / "立场：…" lines, which set its stance.
    Blank lines and lines starting with "#" are ignored. Claims without a stance take `default_stance` (support).
    """
    stripped = text.strip()
    try:
        if stripped.startswith(("[", "{")):
            try:
                data = json.loads(stripped)
            except json.JSONDecodeError as exc:
                raise InputError(f"claims JSON is invalid: {exc.msg} (line {exc.lineno})") from None
            if isinstance(data, dict):
                default_stance = data.get("stance") or default_stance
                data = data.get("claims")
            if not isinstance(data, list):
                raise InputError('claims JSON must be a list or an object with a "claims" list')
            return normalize_claims(data, default_stance)
        items: list[dict] = []
        for raw in text.splitlines():
            if not raw.strip() or raw.lstrip().startswith("#"):
                continue
            if raw[:1] in (" ", "\t") and items:
                line = raw.strip()
                if m := _STANCE_LINE.match(line):
                    items[-1]["stance"] = m.group(1)
                    continue
                ctx = _CONTEXT_PREFIX.sub("", line)
                items[-1]["context"] = f"{items[-1]['context']} {ctx}".strip() if items[-1].get("context") else ctx
                continue
            line, stance = _take_stance(_BULLET.sub("", raw).strip())
            m = _ID_PREFIX.match(line)
            item = {"id": m.group(1) or m.group(2), "text": m.group(3)} if m else {"text": line}
            if stance:
                item["stance"] = stance
            items.append(item)
        return normalize_claims(items, default_stance)
    except ValueError as exc:
        if isinstance(exc, InputError):
            raise
        raise InputError(str(exc)) from None


# ---------- LLM: keywords ----------
def _context_block(claim: Claim) -> str:
    return f"Context: {claim.context}\n" if claim.context else ""


def claim_language(claim: Claim) -> str:
    return "zh" if re.search(r"[一-鿿]", claim.text) else "en"


def coerce_keywords(data: dict, claim: Claim) -> ClaimKeywords:
    """Tolerate imperfect LLM output; never return an empty search."""

    def terms(v) -> list[str]:
        if isinstance(v, str):
            v = [v]
        out = []
        for t in v or []:
            t = re.sub(r'["()]', " ", str(t)).strip()
            t = re.sub(r"\s+", " ", t)
            if t and t.lower() not in {x.lower() for x in out}:
                out.append(t)
        return out

    facets = []
    for f in data.get("facets") or []:
        if isinstance(f, dict):
            concept = terms(f.get("concept"))
            # A descriptive concept ("counter-evidence or competing predictors") is a label, not a phrase any
            # abstract contains: it is searched only when the facet has no terms of its own.
            own = terms(f.get("terms"))
            ts = terms(concept + own) if concept and _searchable_concept(concept[0]) else own or concept
            label = (concept or ts or [""])[0]
        elif isinstance(f, (list, str)):
            ts = terms(f)
            label = ts[0] if ts else ""
        else:
            ts = []
        if ts:
            facets.append(KeywordFacet(concept=label, terms=ts[:6]))
    keywords = terms(data.get("keywords"))
    if not keywords:
        keywords = [_oa_term(f.terms[0]) for f in facets]
    if not keywords and not facets:
        keywords = [claim.text]  # last resort: a plain relevance search on the claim itself
    return ClaimKeywords(facets=facets[:4], keywords=keywords[:10], rationale=str(data.get("rationale") or ""))


def extract_keywords(claim: Claim, llm: LLM) -> ClaimKeywords:
    data = llm.chat_json(
        P.CLAIM_KEYWORDS_SYSTEM,
        P.fill(P.CLAIM_KEYWORDS_USER, claim_id=claim.id, claim=claim.text, context_block=_context_block(claim),
               stance_goal=P.STANCE_GOALS[claim.stance]),
        purpose="claim_keywords",
    )
    return coerce_keywords(data, claim)


def _history(rounds: list[ClaimRound], judged: dict[str, tuple[Paper, ClaimEvidence]]) -> str:
    """What each failed round searched and found, so the revision can follow the stance-specific strategy."""
    lines = []
    for r in rounds:
        facets = " AND ".join("(" + " OR ".join(f.terms) + ")" for f in r.keywords.facets) or "(none)"
        lines.append(f"Round {r.round}: facets {facets}; keywords {', '.join(r.keywords.keywords)}")
        counts = ", ".join(f"{v} {n}" for v, n in sorted(r.verdicts.items())) or "nothing judged"
        lines.append(f"  {r.hits} hits, {r.judged} abstracts judged ({counts}), {r.no_abstract} without abstract")
        nearest = sorted((pe for pe in judged.values() if pe[1].round == r.round and pe[1].verdict != "unrelated"),
                         key=lambda pe: -pe[1].score)[:4]
        for p, ev in nearest:
            lines.append(f"  - \"{p.title[:120]}\" -> {ev.verdict} {ev.score:g}: {ev.evidence[:120]}")
    return "\n".join(lines)


def revise_keywords(claim: Claim, rounds: list[ClaimRound], judged: dict[str, tuple[Paper, ClaimEvidence]],
                    llm: LLM, round_no: int) -> ClaimKeywords:
    data = llm.chat_json(
        P.CLAIM_KEYWORDS_SYSTEM,
        P.fill(P.CLAIM_REVISE_USER, claim_id=claim.id, claim=claim.text, context_block=_context_block(claim),
               stance_goal=P.STANCE_GOALS[claim.stance], stance_strategy=P.STANCE_REVISION[claim.stance],
               history=_history(rounds, judged), round=round_no),
        purpose="claim_revise",
    )
    return coerce_keywords(data, claim)


# ---------- queries ----------
def _searchable_concept(concept: str) -> bool:
    """A short term ("space syntax") rather than a description joined by or/and/vs."""
    words = concept.lower().split()
    return len(words) <= 4 and not {"or", "and", "vs", "vs.", "versus", "/"} & set(words) and "/" not in concept


def _oa_term(term: str) -> str:
    """OpenAlex rejects wildcards inside quoted phrases ("weak* correlation" is a 400) and stems words itself,
    so every * and ? is dropped; WoS keeps them."""
    return re.sub(r"\s+", " ", re.sub(r"[*?]", " ", term)).strip()


def build_claim_queries(kw: ClaimKeywords, years: tuple[int | None, int | None]) -> tuple[list[str], list[str]]:
    """(WoS queries, OpenAlex queries) built deterministically from the LLM's facets and keywords."""
    wos, oa = [], []
    if kw.facets:
        groups = ["(" + " OR ".join(f'"{t}"' for t in f.terms) + ")" for f in kw.facets]
        wos.append(query.ensure_year_clause(query.strip_acronym_truncation("TS=(" + " AND ".join(groups) + ")"), years))
        oa_groups = []
        for f in kw.facets:
            ts = list(dict.fromkeys(t for t in map(_oa_term, f.terms) if t))
            if ts:
                oa_groups.append("(" + " OR ".join(f'"{t}"' for t in ts) + ")")
        if oa_groups:
            oa.append(" AND ".join(oa_groups))
    plain = " ".join(t for t in map(_oa_term, kw.keywords[:6]) if t)
    if plain:
        oa.append(plain)
    return wos, list(dict.fromkeys(oa))


def _within_years(p: Paper, years: tuple[int | None, int | None]) -> bool:
    if p.year is None:
        return True
    start, end = years
    return not ((start is not None and p.year < start) or (end is not None and p.year > end))


def search_round(kw: ClaimKeywords, params: ClaimParams, llm: LLM, oa: OpenAlexClient, wos: WosClient | None,
                 tracer: Tracer = NULL_TRACER) -> tuple[list[str], list[Paper], list[str]]:
    """Run one round of queries on WoS (when configured) and OpenAlex; returns (executed, unique hits, warnings)."""
    wos_qs, oa_qs = build_claim_queries(kw, params.years)
    executed: list[str] = []
    hits: list[Paper] = []
    warnings: list[str] = []
    if wos is not None and wos_qs:
        try:
            done, wos_hits, warns = query.run_wos_queries(wos_qs, wos, llm, params.per_query, tracer)
            executed += done
            warnings += warns
            if wos_hits:
                hits += enrich.enrich_wos_hits(wos_hits, oa)
        except BudgetError:
            raise
        except (WosError, OSError) as exc:  # network and server failures; OpenAlex may still answer
            warnings.append(f"WoS search failed: {type(exc).__name__}")
    for q in oa_qs:
        try:
            hits += oa.search(q, years=params.years, limit=params.per_query)
            executed.append(q)
        except BudgetError:
            raise
        except Exception as exc:  # noqa: BLE001 - one failed query must not end the round
            status = getattr(getattr(exc, "response", None), "status_code", None)
            warnings.append(f"OpenAlex query failed: {q} ({type(exc).__name__}{f' {status}' if status else ''})")
    if not executed:
        raise UpstreamError("No claim search query completed; check network and API configuration")
    unique: dict[str, Paper] = {}
    for h in hits:
        key = h.doi or h.id
        if key in unique:
            if not unique[key].abstract and h.abstract:
                unique[key] = h
            continue
        if _within_years(h, params.years) and not h.retracted:
            unique[key] = h
    return executed, list(unique.values()), warnings


# ---------- LLM: abstract-level judgement ----------
def _paper_block(p: Paper, abstract_chars: int) -> str:
    return f"- id: {p.id}\n  title: {p.title}\n  year: {p.year}\n  abstract: {(p.abstract or '')[:abstract_chars]}"


_VERDICTS = {"supports", "partial", "contradicts", "unrelated"}


def judge_claim(claim: Claim, papers: list[Paper], llm: LLM, *, round_no: int = 1, batch_size: int = 10,
                abstract_chars: int = 1500, workers: int = 4, tracer: Tracer = NULL_TRACER) -> dict[str, ClaimEvidence]:
    """id -> evidence for every paper the LLM judged. The prompt omits the stance so verdicts stay unbiased.

    Papers without an abstract must be filtered out beforehand."""
    if not papers:
        return {}
    system = P.fill(P.CLAIM_JUDGE_SYSTEM, lang=claim_language(claim))

    def run(batch: list[Paper]) -> dict[str, ClaimEvidence]:
        user = P.fill(P.CLAIM_JUDGE_USER, claim_id=claim.id, claim=claim.text, context_block=_context_block(claim),
                      papers="\n".join(_paper_block(p, abstract_chars) for p in batch))
        try:
            data = llm.chat_json(system, user, purpose="claim_judge")
        except BudgetError:
            raise
        except Exception as exc:  # noqa: BLE001 - a failed batch is retried once below
            tracer.warn(f"Claim judgement batch failed: {type(exc).__name__}")
            return {}
        valid = {p.id for p in batch}
        out: dict[str, ClaimEvidence] = {}
        for r in data.get("results") or []:
            try:
                pid = str(r["id"])
                verdict = str(r.get("verdict", "")).strip().lower()
                if pid not in valid or verdict not in _VERDICTS:
                    continue
                out[pid] = ClaimEvidence(claim_id=claim.id, stance=claim.stance, verdict=verdict, round=round_no,
                                         score=max(0.0, min(10.0, float(r["score"]))),
                                         evidence=str(r.get("evidence") or r.get("reason") or ""))
            except (KeyError, TypeError, ValueError):
                continue
        return out

    batches = [papers[i: i + batch_size] for i in range(0, len(papers), batch_size)]
    results: dict[str, ClaimEvidence] = {}
    with ThreadPoolExecutor(max_workers=workers) as ex:
        for part in ex.map(run, batches):
            results.update(part)
    missing = [p for p in papers if p.id not in results]
    for i in range(0, len(missing), batch_size):
        results.update(run(missing[i: i + batch_size]))
    if not results:
        raise UpstreamError("Claim judgement produced no valid verdicts; the claim was not judged")
    if len(results) < len(papers):
        tracer.warn(f"Claim judgement incomplete: {len(papers) - len(results)} abstracts have no verdict")
    return results


def _rank_for_judging(papers: list[Paper], kw: ClaimKeywords, claim: Claim, keep: int) -> list[Paper]:
    if len(papers) <= keep:
        return papers
    terms = [*kw.keywords, *(t for f in kw.facets for t in f.terms), claim.text]
    scores = screen.bm25_scores(screen.tokenize(" ".join(terms).replace("*", "")), papers)
    return [p for p, _ in sorted(zip(papers, scores), key=lambda x: -x[1])[:keep]]


def is_citable(ev: ClaimEvidence, stance: str, threshold: float) -> bool:
    return ev.verdict in CITABLE_VERDICTS[stance] and ev.score >= threshold


# ---------- the loop ----------
def search_claim(claim: Claim, params: ClaimParams, llm: LLM, oa: OpenAlexClient, wos: WosClient | None,
                 tracer: Tracer = NULL_TRACER, log: Log = print) -> tuple[ClaimReport, list[Paper]]:
    """Search until at least one abstract is citable for the claim's stance.

    Returns the report and the citable papers (strongest first, each carrying its ClaimEvidence).
    Raises NoCitableLiteratureError ("无法检索到可引用文献") after `params.max_rounds` rounds without a citable
    paper; the exception's `report` attribute holds every round for auditing. Upstream and budget failures propagate
    unchanged: they are not evidence that no citable literature exists.
    """
    report = ClaimReport(claim=claim)
    judged: dict[str, tuple[Paper, ClaimEvidence]] = {}  # paper key -> verdict, reused across rounds
    seen_queries: set[tuple[str, ...]] = set()
    tag = f"[{claim.id}·{claim.stance}]"
    for round_no in range(1, params.max_rounds + 1):
        if round_no == 1:
            log(f"{tag} Deriving keywords from the claim (DeepSeek)…")
            kw = extract_keywords(claim, llm)
        else:
            log(f"{tag} Nothing citable; revising keywords for stance {claim.stance} "
                f"(round {round_no}/{params.max_rounds})…")
            kw = revise_keywords(claim, report.rounds, judged, llm, round_no)
        rnd = ClaimRound(round=round_no, keywords=kw)
        report.rounds.append(rnd)
        wos_qs, oa_qs = build_claim_queries(kw, params.years)
        signature = tuple(wos_qs + oa_qs)
        if signature in seen_queries:
            rnd.warnings.append("keyword revision repeated an earlier round")
        seen_queries.add(signature)
        log(f"{tag}   facets: " + " AND ".join("(" + " | ".join(f.terms) + ")" for f in kw.facets)
            if kw.facets else f"{tag}   keywords: {', '.join(kw.keywords)}")

        executed, hits, warns = search_round(kw, params, llm, oa, wos, tracer)
        rnd.queries, rnd.hits = executed, len(hits)
        rnd.warnings += warns
        for w in warns:
            log(f"[yellow]  ⚠ {w}[/]")
        fresh = [h for h in hits if (h.doi or h.id) not in judged]
        with_abstract = [h for h in fresh if h.abstract]
        rnd.no_abstract = len(fresh) - len(with_abstract)
        to_judge = _rank_for_judging(with_abstract, kw, claim, params.judge_max)
        rnd.judged = len(to_judge)
        log(f"{tag}   {len(hits)} hits ({len(fresh)} new, {rnd.no_abstract} without abstract); "
            f"judging {len(to_judge)} abstracts against the claim…")
        verdicts = judge_claim(claim, to_judge, llm, round_no=round_no, tracer=tracer) if to_judge else {}
        for p in to_judge:
            if p.id in verdicts:
                judged[p.doi or p.id] = (p, verdicts[p.id])
        rnd.verdicts = dict(Counter(ev.verdict for ev in verdicts.values()))
        citable = sorted(
            ((p, ev) for p, ev in judged.values() if ev.round == round_no and is_citable(ev, claim.stance,
                                                                                       params.threshold)),
            key=lambda pe: (-pe[1].score, -(pe[0].cited_by_count or pe[0].wos_times_cited or 0)),
        )[: params.max_per_claim]
        rnd.citable = [p.id for p, _ in citable]
        tracer.log("claim_round", claim=claim.id, stance=claim.stance, round=round_no, queries=executed,
                   hits=rnd.hits, judged=rnd.judged, verdicts=rnd.verdicts, citable=rnd.citable)
        if citable:
            report.status = "found"
            report.citable = rnd.citable
            papers = []
            for p, ev in citable:
                p = p.model_copy(deep=True)
                p.claim_evidence = [ev]
                p.relevance = Relevance(score=ev.score, reason=f"[{claim.id} {ev.verdict}] {ev.evidence}")
                papers.append(p)
            log(f"[green]{tag}   ✓ {len(papers)} citable paper(s) in round {round_no}[/]")
            return report, papers
        log(f"[yellow]{tag}   nothing citable for stance {claim.stance} in round {round_no} "
            f"({', '.join(f'{v} {n}' for v, n in sorted(rnd.verdicts.items())) or 'nothing judged'})[/]")
    exc = NoCitableLiteratureError(claim.id, params.max_rounds)
    report.error = str(exc)
    exc.report = report
    raise exc
