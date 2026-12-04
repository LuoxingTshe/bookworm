"""Data models: the single source of truth for the corpus.json schema."""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Literal

from pydantic import BaseModel, Field, field_validator

Origin = Literal["seed", "wos_search", "openalex_search", "backward", "forward", "cocited", "agent"]
RelationLabel = Literal["extends", "uses_method", "uses_data", "compares", "critiques", "background"]


class ResearchIntent(BaseModel):
    """Legacy: read from corpora built by Bookworm 2.0 intent-driven runs; no longer produced."""

    topic: str
    research_questions: list[str] = Field(default_factory=list)
    core_concepts: list[str] = Field(default_factory=list)
    keywords_en: list[str] = Field(default_factory=list)
    synonyms: dict[str, list[str]] = Field(default_factory=dict)
    exclude: list[str] = Field(default_factory=list)
    year_range: tuple[int | None, int | None] = (None, None)
    doc_types: list[str] = Field(default_factory=list)
    language: str = "en"


class Relevance(BaseModel):
    score: float
    reason: str = ""
    flag: str | None = None  # e.g. "no_abstract": scored from the title only


# ---------- claim-driven retrieval ----------
Verdict = Literal["supports", "partial", "contradicts", "unrelated"]
Stance = Literal["support", "oppose", "neutral"]
STANCES: tuple[str, ...] = ("support", "oppose", "neutral")
STANCE_ALIASES: dict[str, str] = {
    "support": "support", "supports": "support", "supporting": "support", "pro": "support",
    "支持": "support", "正": "support", "正面": "support",
    "oppose": "oppose", "opposes": "oppose", "opposing": "oppose", "against": "oppose", "contra": "oppose",
    "refute": "oppose", "counter": "oppose", "反对": "oppose", "反": "oppose", "反面": "oppose", "质疑": "oppose",
    "neutral": "neutral", "balanced": "neutral", "中立": "neutral", "中性": "neutral",
}
# Verdicts that make a paper citable for a claim under each stance.
CITABLE_VERDICTS: dict[str, frozenset[str]] = {
    "support": frozenset({"supports"}),
    "oppose": frozenset({"contradicts"}),
    "neutral": frozenset({"supports", "partial", "contradicts"}),
}


def parse_stance(value) -> str | None:
    """Map a stance or alias (支持 / 反对 / 中立, support / oppose / neutral, …) to its canonical name."""
    if value is None or (isinstance(value, str) and not value.strip()):
        return None
    stance = STANCE_ALIASES.get(str(value).strip().lower())
    if stance is None:
        raise ValueError(f"unknown stance {value!r}; use support (支持), oppose (反对) or neutral (中立)")
    return stance


class Claim(BaseModel):
    """One statement from a manuscript that needs a citable source.

    stance is the preset position the citation must take: support (支持) needs papers that support the claim,
    oppose (反对) papers that contradict it, neutral (中立) any paper that directly addresses it. It steers the
    keywords, their revision between rounds, and which verdicts count as citable.
    """

    id: str
    text: str
    context: str | None = None  # surrounding manuscript text or field, to disambiguate terminology
    stance: Stance = "support"

    @field_validator("stance", mode="before")
    @classmethod
    def _canonical_stance(cls, value):
        return parse_stance(value) or "support"


MAX_CLAIMS = 50


def normalize_claims(value, default_stance: str | None = None) -> list[Claim]:
    """Accept a claim string, or a list of strings / dicts / Claims; assign ids C1, C2, … where missing.

    Claims without an explicit stance take `default_stance` (default: support)."""
    if value is None:
        return []
    if isinstance(value, (str, dict, Claim)):
        value = [value]
    if not isinstance(value, (list, tuple)):
        raise ValueError("claims must be a list")
    default = parse_stance(default_stance) or "support"
    out: list[Claim] = []
    for i, item in enumerate(value, 1):
        if isinstance(item, Claim):
            item = item.model_dump()
        elif isinstance(item, str):
            item = {"text": item}
        elif not isinstance(item, dict):
            raise ValueError(f"claim {i} must be a string or an object with a text field")
        text = str(item.get("text") or "").strip()
        if not text:
            raise ValueError(f"claim {i} has no text")
        cid = str(item.get("id") or f"C{i}").strip()
        unknown = set(item) - {"id", "text", "context", "stance"}
        if unknown:
            raise ValueError(f"claim {cid} has unknown field(s): {', '.join(sorted(unknown))}")
        context = str(item.get("context") or "").strip() or None
        out.append(Claim(id=cid, text=text, context=context, stance=parse_stance(item.get("stance")) or default))
    ids = [c.id for c in out]
    if len(set(ids)) != len(ids):
        raise ValueError("claim ids must be unique")
    if len(out) > MAX_CLAIMS:
        raise ValueError(f"at most {MAX_CLAIMS} claims per request")
    return out


class KeywordFacet(BaseModel):
    """A concept a matching paper must mention; terms are interchangeable English variants (OR)."""

    concept: str
    terms: list[str] = Field(default_factory=list)


class ClaimKeywords(BaseModel):
    """LLM-derived search terms for one claim; facets are combined with AND."""

    facets: list[KeywordFacet] = Field(default_factory=list)
    keywords: list[str] = Field(default_factory=list)
    rationale: str = ""


class ClaimEvidence(BaseModel):
    """What one paper's abstract says about one claim (the judgement does not see the stance)."""

    claim_id: str
    stance: Stance = "support"  # the stance the paper was accepted for
    verdict: Verdict
    score: float  # 0-10 strength of the abstract's evidence for its verdict
    evidence: str = ""  # what in the abstract bears on the claim
    round: int = 1


class ClaimRound(BaseModel):
    round: int
    keywords: ClaimKeywords
    queries: list[str] = Field(default_factory=list)
    hits: int = 0  # unique records returned by all sources
    judged: int = 0  # abstracts sent to the LLM
    no_abstract: int = 0  # skipped: the claim cannot be judged without an abstract
    verdicts: dict[str, int] = Field(default_factory=dict)  # verdict -> count among this round's judged abstracts
    citable: list[str] = Field(default_factory=list)  # paper ids matching the claim's stance
    warnings: list[str] = Field(default_factory=list)


class ClaimReport(BaseModel):
    claim: Claim
    status: Literal["found", "failed"] = "failed"
    rounds: list[ClaimRound] = Field(default_factory=list)
    citable: list[str] = Field(default_factory=list)  # paper ids, strongest first
    error: str | None = None


class PaperRecord(BaseModel):
    id: str  # OpenAlex W-id; when unmatched, "WOS:<uid>"
    doi: str | None = None
    wos_uid: str | None = None
    title: str = ""
    authors: list[str] = Field(default_factory=list)
    year: int | None = None
    venue: str | None = None
    abstract: str | None = None
    keywords: list[str] = Field(default_factory=list)
    cited_by_count: int | None = None
    wos_times_cited: int | None = None
    is_seed: bool = False
    retracted: bool = False  # OpenAlex is_retracted
    origin: Origin = "wos_search"
    hop: int = 0
    relevance: Relevance | None = None
    referenced_works: list[str] = Field(default_factory=list)
    external_refs_count: int = 0
    external_cited_by: int = 0
    notes: list[str] = Field(default_factory=list)
    claim_evidence: list[ClaimEvidence] = Field(default_factory=list)  # claims this paper can be cited for

    @property
    def text(self) -> str:
        return f"{self.title}. {self.abstract or ''} {' '.join(self.keywords)}"


class Paper(PaperRecord):
    # Original records, including the representative, before version consolidation.
    # Flat snapshots preserve DOI, year, references, scores and provenance without recursion.
    versions: list[PaperRecord] = Field(default_factory=list)


class EdgeRelation(BaseModel):
    label: RelationLabel
    rationale: str = ""


class Edge(BaseModel):
    source: str  # citing paper
    target: str  # cited paper
    type: Literal["cites"] = "cites"
    provenance: str = "openalex"
    relation: EdgeRelation | None = None
    record_pairs: list[tuple[str, str]] = Field(default_factory=list)  # original citing/cited version ids


class Usage(BaseModel):
    deepseek_prompt_tokens: int = 0
    deepseek_completion_tokens: int = 0
    deepseek_calls: int = 0
    wos_requests: int = 0
    openalex_requests: int = 0


class HopStat(BaseModel):
    hop: int
    candidates: int  # new unique records found in this hop
    screened: int  # sent to the LLM after the BM25 prefilter
    relevant: int  # scored >= threshold


class Prisma(BaseModel):
    """PRISMA-style flow of one build. Counts are unique records after dedup, except search_duplicates."""

    identified: dict[str, int] = Field(default_factory=dict)  # by origin
    search_duplicates: int = 0  # search hits that were already in the pool
    not_screened: int = 0  # cut by the BM25 prefilter (or the LLM returned no score)
    screened: int = 0
    excluded_low_relevance: int = 0
    excluded_retracted: int = 0
    excluded_over_cap: int = 0
    excluded_out_of_year: int = 0
    included: int = 0
    hops: list[HopStat] = Field(default_factory=list)
    stop_reason: str | None = None
    agent_added: int = 0


class Meta(BaseModel):
    version: str = "1"
    complete: bool = True
    warnings: list[str] = Field(default_factory=list)
    stop_reason: str | None = None
    created_at: str = Field(default_factory=lambda: datetime.now(timezone.utc).isoformat(timespec="seconds"))
    prompt: str = ""
    seeds: list[str] = Field(default_factory=list)
    intent: ResearchIntent | None = None  # legacy: corpora built by the removed intent-driven modes
    claims: list[ClaimReport] = Field(default_factory=list)  # claim-driven runs only
    queries: list[str] = Field(default_factory=list)
    params: dict = Field(default_factory=dict)
    usage: Usage = Field(default_factory=Usage)
    summary: str | None = None
    prisma: Prisma | None = None
    deduplication: dict = Field(default_factory=dict)


class Corpus(BaseModel):
    meta: Meta = Field(default_factory=Meta)
    papers: list[Paper] = Field(default_factory=list)
    edges: list[Edge] = Field(default_factory=list)
    stats: dict = Field(default_factory=dict)


# ---------- claim trees ----------
# A main claim decomposed into sub-claims whose leaves are searched like ordinary claims. The tree records who
# proposed the decomposition, how each node was interpreted, every leaf search and the researcher's decision on
# unfound node; assessments are derived from the leaf outcomes by ClaimTree.rollup(). The program never calls
# anything a research gap: a leaf without literature is "unfound", and only the researcher's decision "gap"
# declares a true gap.
TREE_VERSION = "1"
MAX_TREE_DEPTH = 3  # the root is depth 1
MAX_TREE_LEAVES = 20
Assessment = Literal["pending", "supported", "contested", "contradicted", "addressed", "partial", "unfound"]
Decision = Literal["gap", "retrieval_limit", "drop"]  # gap: a true research gap, declared only by the researcher


class LeafOutcome(BaseModel):
    """One search of a leaf, as reported by run / task / search_claims for the claim with the leaf's id."""

    stance: Stance = "support"
    status: Literal["found", "failed", "not_attempted"] = "failed"
    run_id: str | None = None  # run directory name; a leaf may be searched again in later runs
    rounds: int = 0
    citable: list[str] = Field(default_factory=list)  # paper ids, strongest first

    @field_validator("stance", mode="before")
    @classmethod
    def _canonical_stance(cls, value):
        return parse_stance(value) or "support"


class TreeNode(BaseModel):
    """A claim in the tree. A node with children holds when its children hold, all of them or any one."""

    id: str
    text: str  # the statement as searched (English for retrieval)
    original: str | None = None  # the researcher's own wording, e.g. the Chinese main claim
    interpretation: str | None = None  # the reading chosen when the wording allows several
    alternatives: list[str] = Field(default_factory=list)  # readings considered and not chosen
    role: str | None = None  # why the parent needs this node, e.g. "acquisition accuracy"
    context: str | None = None  # extra disambiguation passed to the search with the ancestors
    stance: Stance = "support"  # the stance a search of this leaf uses
    combine: Literal["all", "any"] = "all"  # how children establish this node
    children: list[TreeNode] = Field(default_factory=list)
    outcomes: list[LeafOutcome] = Field(default_factory=list)  # leaves only
    assessment: Assessment = "pending"  # derived; recomputed by ClaimTree.rollup()
    decision: Decision | None = None  # the researcher's reading of an unfound or weak branch
    note: str | None = None

    @field_validator("stance", mode="before")
    @classmethod
    def _canonical_stance(cls, value):
        return parse_stance(value) or "support"

    @property
    def is_leaf(self) -> bool:
        return not self.children

    def walk(self, depth: int = 1, ancestors: tuple[TreeNode, ...] = ()):
        """Yield (node, depth, ancestors) depth-first, parents before children."""
        yield self, depth, ancestors
        for child in self.children:
            yield from child.walk(depth + 1, (*ancestors, self))


def _leaf_assessment(outcomes: list[LeafOutcome]) -> str:
    found = {o.stance for o in outcomes if o.status == "found"}
    failed = {o.stance for o in outcomes if o.status == "failed"}
    if "support" in found:
        return "contested" if "oppose" in found else "supported"
    if "oppose" in found:
        return "contradicted"
    if "neutral" in found:
        return "addressed"
    return "unfound" if failed else "pending"


def _combine(node: TreeNode, children: list[str]) -> str:
    if node.combine == "any" and "supported" in children:
        return "supported"
    if "pending" in children:
        return "pending"
    if all(a == "supported" for a in children):
        return "supported"
    if all(a == "unfound" for a in children):
        return "unfound"
    if any(a in ("contested", "contradicted") for a in children):
        return "contested"
    return "partial"


class ClaimTree(BaseModel):
    """A decomposed main claim, saved with the runs that searched its leaves."""

    version: str = TREE_VERSION
    root: TreeNode
    decomposer: str = "human"  # e.g. "bookworm:<model>:<prompt version>", "agent:<client>", "human"
    edited: bool = False  # a person changed the proposed decomposition
    created_at: str = Field(default_factory=lambda: datetime.now(timezone.utc).isoformat(timespec="seconds"))

    @field_validator("root")
    @classmethod
    def _valid_shape(cls, root: TreeNode) -> TreeNode:
        ids, leaves = set(), 0
        for node, depth, _ in root.walk():
            if node.id in ids:
                raise ValueError(f"tree node ids must be unique; {node.id!r} repeats")
            ids.add(node.id)
            if depth > MAX_TREE_DEPTH:
                raise ValueError(f"node {node.id} is deeper than {MAX_TREE_DEPTH} levels")
            if node.children and len(node.children) < 2:
                raise ValueError(f"node {node.id} has one child; split it into two or more, or make it a leaf")
            if node.children and node.outcomes:
                raise ValueError(f"node {node.id} has children, so only its leaves can carry search outcomes")
            leaves += node.is_leaf
        if root.is_leaf:
            raise ValueError("a claim tree needs at least two sub-claims under the main claim")
        if leaves > MAX_TREE_LEAVES:
            raise ValueError(f"at most {MAX_TREE_LEAVES} leaves per tree")
        return root

    def nodes(self) -> dict[str, TreeNode]:
        return {node.id: node for node, _, _ in self.root.walk()}

    def leaf_claims(self, *, include_decided: bool = False) -> list[Claim]:
        """The leaves as claims for one request, each with its chain of parent claims as context.

        Leaves under a branch the researcher dropped are left out unless include_decided."""
        out = []
        for node, _, ancestors in self.root.walk():
            if not node.is_leaf:
                continue
            if not include_decided and any(n.decision == "drop" for n in (*ancestors, node)):
                continue
            chain = " > ".join(a.text for a in ancestors)
            role = f" ({node.role})" if node.role else ""
            context = f"Sub-claim of: {chain}{role}." + (f" {node.context}" if node.context else "")
            out.append(Claim(id=node.id, text=node.text, context=context, stance=node.stance))
        return out

    def rollup(self) -> ClaimTree:
        """Derive every node's assessment from the leaf outcomes, bottom-up, in place."""
        def visit(node: TreeNode) -> str:
            if node.is_leaf:
                node.assessment = _leaf_assessment(node.outcomes)
            else:
                assessed = [(visit(c), c.decision) for c in node.children]
                kept = [a for a, decision in assessed if decision != "drop"]
                node.assessment = _combine(node, kept) if kept else "pending"
            return node.assessment
        visit(self.root)
        return self
