"""Claim-driven retrieval: stances, keyword derivation, abstract judgement, stance-guided revision and the 5-round give-up."""
import json
from pathlib import Path

import pytest
from typer.testing import CliRunner

from conftest import DOCKING, OFF_TOPIC, UNIVERSE, FakeLLM, FakeOA
from bookworm import cli, service
from bookworm.config import Settings
from bookworm.errors import InputError, NoCitableLiteratureError, UpstreamError
from bookworm.llm import prompts as P
from bookworm.models import Claim, Corpus, Paper
from bookworm.pipeline import query
from bookworm.pipeline.claims import (ClaimParams, build_claim_queries, claim_params_for_tier, coerce_keywords,
                                      parse_claims_text, search_claim)
from bookworm.requests import ResearchRequest
from bookworm.sources.wos import WosQueryError
from bookworm.trace import Tracer

runner = CliRunner()
CLAIM = Claim(id="C1", text="图神经网络已被用于分子对接。")
QUIET = dict(log=lambda m: None)


def _params(claim=CLAIM, **kw):
    return ClaimParams(claims=[claim], source="openalex", **kw)


def _search(llm, claim=CLAIM, oa=None, wos=None, tracer=None, **kw):
    return search_claim(claim, _params(claim, **kw), llm, oa or FakeOA(), wos, tracer or Tracer(), **QUIET)


# ---------- the loop ----------
def test_revises_keywords_until_an_abstract_supports_the_claim(tmp_path):
    llm = FakeLLM(keywords=[OFF_TOPIC, DOCKING])
    report, papers = _search(llm, tracer=Tracer(tmp_path / "t.jsonl"))
    assert report.status == "found" and len(report.rounds) == 2
    assert llm.calls.count("claim_keywords") == 1 and llm.calls.count("claim_revise") == 1
    assert report.rounds[0].citable == [] and report.rounds[0].verdicts == {"unrelated": 1}
    assert report.citable == ["W6"] and [p.id for p in papers] == ["W6"]
    ev = papers[0].claim_evidence[0]
    assert (ev.claim_id, ev.stance, ev.verdict, ev.round) == ("C1", "support", "supports", 2)
    assert papers[0].relevance.score == 8
    revise = llm.prompts[llm.calls.index("claim_revise")]
    assert "Round 1" in revise and "unrelated 1" in revise and "round 2" in revise
    assert P.STANCE_GOALS["support"] in revise and P.STANCE_REVISION["support"] in revise
    trace = [json.loads(line) for line in (tmp_path / "t.jsonl").read_text().splitlines()]
    assert [t["round"] for t in trace if t["kind"] == "claim_round"] == [1, 2]


def test_oppose_stance_wants_contradicting_abstracts_and_guides_revision():
    claim = Claim(id="C1", text="Message passing is useless for molecules", stance="反对")
    rules = {"C1": [(r"docking", "supports", 9), (r"message passing", "contradicts", 7)]}
    llm = FakeLLM(keywords=[OFF_TOPIC, DOCKING], verdicts=rules)
    report, papers = _search(llm, claim)
    assert claim.stance == "oppose" and len(report.rounds) == 2
    assert [p.id for p in papers] == ["W1"]  # the supporting docking paper (W6) is not citable for "oppose"
    assert papers[0].claim_evidence[0].verdict == "contradicts"
    keywords_prompt, revise = llm.prompts[0], llm.prompts[llm.calls.index("claim_revise")]
    assert P.STANCE_GOALS["oppose"] in keywords_prompt
    assert P.STANCE_REVISION["oppose"] in revise and "counter-evidence" in revise
    # the judge never sees the stance, so it cannot bend verdicts towards the wanted answer
    judge = llm.prompts[llm.calls.index("claim_judge")]
    assert "Stance" not in judge and "oppose" not in judge.lower()


def test_neutral_stance_accepts_any_direct_engagement():
    rules = {"C1": [(r"docking", "partial", 7)]}
    neutral = Claim(id="C1", text="GNNs dock molecules", stance="neutral")
    _, papers = _search(FakeLLM(verdicts=rules), neutral, max_rounds=1)
    assert [p.id for p in papers] == ["W6"] and papers[0].claim_evidence[0].verdict == "partial"
    with pytest.raises(NoCitableLiteratureError):  # the same partial abstract does not support the claim
        _search(FakeLLM(verdicts=rules), Claim(id="C1", text="GNNs dock molecules"), max_rounds=1)


def test_gives_up_after_five_rounds_with_no_citable_literature():
    llm = FakeLLM(keywords=[OFF_TOPIC], verdicts={"C1": []})
    with pytest.raises(NoCitableLiteratureError) as info:
        _search(llm)
    exc = info.value
    assert str(exc).startswith("无法检索到可引用文献") and exc.code == "no_citable_literature"
    assert exc.claim_ids == ["C1"] and exc.rounds == 5
    assert len(exc.report.rounds) == 5 and exc.report.status == "failed"
    assert llm.calls.count("claim_keywords") == 1 and llm.calls.count("claim_revise") == 4
    assert llm.calls.count("claim_judge") == 1  # an abstract judged once is not re-judged in later rounds
    assert "repeated an earlier round" in exc.report.rounds[1].warnings[0]


def test_max_rounds_is_configurable():
    with pytest.raises(NoCitableLiteratureError) as info:
        _search(FakeLLM(keywords=[OFF_TOPIC]), max_rounds=2)
    assert len(info.value.report.rounds) == 2


def test_claims_are_judged_from_abstracts_only():
    universe = {k: v.model_copy(deep=True) for k, v in UNIVERSE.items()}
    universe["W6"].abstract = None
    llm = FakeLLM()
    with pytest.raises(NoCitableLiteratureError) as info:
        _search(llm, oa=FakeOA(universe), max_rounds=1)
    assert info.value.report.rounds[0].no_abstract == 1 and "W6" not in llm.prompts[-1]


def test_low_scores_are_not_citable():
    with pytest.raises(NoCitableLiteratureError):
        _search(FakeLLM(verdicts={"C1": [(r"docking", "supports", 5)]}), max_rounds=1)
    _, papers = _search(FakeLLM(verdicts={"C1": [(r"docking", "supports", 5)]}), max_rounds=1, threshold=5)
    assert [p.id for p in papers] == ["W6"]


def test_upstream_failure_is_not_reported_as_missing_literature():
    class DownOA(FakeOA):
        def search(self, *args, **kwargs):
            raise ConnectionError("offline")

    with pytest.raises(UpstreamError):
        _search(FakeLLM(), oa=DownOA())


class FakeWos:
    def __init__(self, ids=("W6",)):
        self.ids, self.queries = ids, []

    def search_all(self, q, max_results=50, sort=None, seen=None, max_pages=None):
        self.queries.append(q)
        if "broken" in q:
            raise WosQueryError(400, "syntax error near ((")
        return len(self.ids), [Paper(id=f"WOS:{i}", wos_uid=f"WOS:{i}", doi=UNIVERSE[i].doi, title=UNIVERSE[i].title,
                                     year=UNIVERSE[i].year, wos_times_cited=5) for i in self.ids]


def test_wos_and_openalex_are_both_searched():
    class CountingOA(FakeOA):
        def __init__(self):
            super().__init__()
            self.queries = []

        def search(self, query, **kwargs):
            self.queries.append(query)
            return super().search(query, **kwargs)

    wos, oa = FakeWos(), CountingOA()
    report, papers = search_claim(CLAIM, ClaimParams(claims=[CLAIM], source="wos", years=(2020, 2024)),
                                  FakeLLM(), oa, wos, **QUIET)
    assert wos.queries == ['(TS=(("graph neural network" OR "GNN") AND ("molecular docking" OR "docking"))) '
                           'AND PY=(2020-2024)']
    assert oa.queries and report.rounds[0].queries[0] == wos.queries[0]
    assert papers[0].id == "W6" and papers[0].wos_uid == "WOS:W6"


def test_wos_query_fixup_and_helpers():
    executed, hits, warns = query.run_wos_queries(["TS=((broken"], FakeWos(), FakeLLM(), 10)
    assert executed == ['TS=("graph neural network*")'] and hits and any("rewritten" in w for w in warns)
    assert query.ensure_year_clause("TS=(a)", (2018, None)) == "(TS=(a)) AND PY=(2018-2100)"
    assert query.ensure_year_clause("TS=(a) AND PY=(2020-2021)", (2018, 2019)) == "TS=(a) AND PY=(2020-2021)"
    assert query.ensure_year_clause("TS=(a)", (None, None)) == "TS=(a)"
    assert query.strip_acronym_truncation('TS=("GNN*" OR "graph attention network*")') == \
        'TS=("GNN" OR "graph attention network*")'


def test_keyword_coercion_and_query_building():
    kw = coerce_keywords({"facets": [{"concept": "point cloud*", "terms": ["point cloud*", "LiDAR", '"TLS"']},
                                     ["visibility", "viewshed"], {"terms": []}], "keywords": "3D visibility"}, CLAIM)
    assert [f.terms for f in kw.facets] == [["point cloud*", "LiDAR", "TLS"], ["visibility", "viewshed"]]
    wos, oa = build_claim_queries(kw, (2018, None))
    assert wos == ['(TS=(("point cloud*" OR "LiDAR" OR "TLS") AND ("visibility" OR "viewshed"))) AND PY=(2018-2100)']
    assert oa == ['("point cloud" OR "LiDAR" OR "TLS") AND ("visibility" OR "viewshed")', "3D visibility"]
    assert coerce_keywords({}, CLAIM).keywords == [CLAIM.text]
    # A facet without terms falls back to its concept; a short concept missing from the terms is searched too
    assert coerce_keywords({"facets": [{"concept": "viewshed"}]}, CLAIM).facets[0].terms == ["viewshed"]
    assert coerce_keywords({"facets": [{"concept": "viewshed", "terms": ["isovist"]}]}, CLAIM).facets[0].terms == \
        ["viewshed", "isovist"]


def test_concept_label_is_not_searched_and_openalex_gets_no_wildcards():
    # Live run 2026-12-02: the label "counter-evidence or competing predictors" was searched as an exact phrase,
    # and OpenAlex answered 400 to "weak* correlation" (wildcards are not allowed inside quoted phrases)
    kw = coerce_keywords({"facets": [
        {"concept": "space syntax", "terms": ["space syntax", "axial integration"]},
        {"concept": "counter-evidence or competing predictors",
         "terms": ["limitation*", "weak* correlation", "no significant", "fail?"]}],
        "keywords": ["space syntax limitation*", "weak* correlation"]}, CLAIM)
    assert kw.facets[1].concept == "counter-evidence or competing predictors"
    assert all("counter-evidence" not in t for f in kw.facets for t in f.terms)
    wos, oa = build_claim_queries(kw, (None, None))
    assert '"weak* correlation"' in wos[0] and '"limitation*"' in wos[0]  # WoS supports truncation
    assert oa == ['("space syntax" OR "axial integration") AND '
                  '("limitation" OR "weak correlation" OR "no significant" OR "fail")',
                  "space syntax limitation weak correlation"]
    assert not any(ch in q for q in oa for ch in "*?")


# ---------- input ----------
def test_structured_claim_text_with_stances():
    text = """# Claims for section 2
- C1: Point clouds enable 3D visibility analysis.
  context: landscape architecture
1. [H2] [反对] 古典园林的可见性随路径变化
    背景：苏州园林
- Plain claim without an id 【中立】
- C4: Viewsheds need terrain models
  stance: oppose
"""
    claims = parse_claims_text(text)
    assert [(c.id, c.text, c.context, c.stance) for c in claims] == [
        ("C1", "Point clouds enable 3D visibility analysis.", "landscape architecture", "support"),
        ("H2", "古典园林的可见性随路径变化", "苏州园林", "oppose"),
        ("C3", "Plain claim without an id", None, "neutral"),
        ("C4", "Viewsheds need terrain models", None, "oppose"),
    ]
    assert [c.stance for c in parse_claims_text("- a\n- b [support]", default_stance="中立")] == ["neutral", "support"]
    data = '{"stance": "oppose", "claims": ["a", {"id": "X", "text": "b", "stance": "支持"}]}'
    assert [(c.id, c.stance) for c in parse_claims_text(data)] == [("C1", "oppose"), ("X", "support")]
    for bad in ('[{"id": "A", "text": "a"}, {"id": "A", "text": "b"}]', "[1, ", "- a [支持] [反对]",
                '[{"text": "a", "stance": "maybe"}]'):
        with pytest.raises(InputError):
            parse_claims_text(bad)
    with pytest.raises(InputError):
        claim_params_for_tier("quick", [])


def test_request_validation():
    r = ResearchRequest(claims=["a claim", {"text": "b", "stance": "反对"}], stance="neutral")
    assert [(c.id, c.stance) for c in r.claims] == [("C1", "neutral"), ("C2", "oppose")]
    assert r.protocol_version == "2" and r.max_rounds == 5 and r.prompt is None
    assert ResearchRequest.model_validate(json.loads(r.model_dump_json())) == r
    for bad in [dict(), dict(claims=[]), dict(claims=[""]), dict(claims=["x"], max_rounds=0),
                dict(claims=["x"], stance="maybe"), dict(claims=["x"], years=(2026, 2020))]:
        with pytest.raises(ValueError):
            ResearchRequest(**bad)
    for legacy in [dict(prompt="x"), dict(claims=["x"], mode="agent"), dict(claims=["x"], protocol_version="1"),
                   dict(claims=["x"], seeds=["W1"])]:
        with pytest.raises(ValueError, match="protocol 1"):
            ResearchRequest(**legacy)


# ---------- service and CLI contract ----------
@pytest.fixture
def local(monkeypatch, tmp_path):
    s = Settings(_env_file=None, deepseek_api_key="fake", wos_api_key="",
                 scib_cache_dir=tmp_path / "cache", scib_corpora_dir=tmp_path / "runs")
    monkeypatch.setattr(service, "get_settings", lambda: s)
    return s


def install(monkeypatch, llm):
    monkeypatch.setattr(service, "make_clients", lambda settings, tracer, source, run=None: (llm, FakeOA(), None))
    return llm


def output(args, *, code=0, input=None):
    result = runner.invoke(cli.app, args, input=input)
    assert result.exit_code == code, result.output
    assert len(result.stdout.strip().splitlines()) == 1, result.output
    return json.loads(result.stdout)


def test_run_writes_a_cited_corpus(local, monkeypatch, tmp_path):
    install(monkeypatch, FakeLLM(keywords=[OFF_TOPIC, DOCKING]))
    path = tmp_path / "claims.md"
    path.write_text("- C1: GNNs have been applied to molecular docking\n", encoding="utf-8")
    data = output(["--json", "-q", "run", "--file", str(path), "--years", "2018-2025"])
    r = service.RunResult.model_validate(data)
    assert r.complete and r.command == "run" and r.source == "openalex" and r.protocol_version == "2"
    assert [(c.id, c.stance, c.status, c.rounds) for c in r.claims] == [("C1", "support", "found", 2)]
    assert r.claims[0].citable[0].id == "W6" and r.claims[0].citable[0].verdict == "supports"
    corpus = Corpus.model_validate_json(Path(r.corpus).read_text())
    assert [p.id for p in corpus.papers] == ["W6"] and corpus.meta.claims[0].status == "found"
    assert corpus.meta.intent is None and corpus.meta.queries and r.summary.topic
    for out in r.outputs.values():
        assert Path(out).is_file()
    info = service.write_obsidian(corpus, Path(r.corpus))
    overview = Path(info.overview).read_text(encoding="utf-8")
    assert "## Claims" in overview and "✓ **C1**［支持］" in overview


def test_all_claims_failing_raises_no_citable_literature(local, monkeypatch):
    install(monkeypatch, FakeLLM(keywords=[OFF_TOPIC]))
    data = output(["--json", "-q", "run", "GNNs dock molecules", "--stance", "反对"], code=4)
    assert data["ok"] is False and data["error"]["code"] == "no_citable_literature"
    assert data["error"]["message"].startswith("无法检索到可引用文献")
    assert data["claims"][0]["status"] == "failed" and data["claims"][0]["rounds"] == 5
    assert data["claims"][0]["stance"] == "oppose"
    saved = json.loads(Path(data["outputs"]["result"]).read_text())
    assert saved["complete"] is False and saved["error"]["code"] == "no_citable_literature"

    with pytest.raises(NoCitableLiteratureError) as info:
        service.run({"claims": ["GNNs dock molecules"], "max_rounds": 1})
    assert info.value.result.command == "run" and not info.value.result.complete


def test_one_failed_claim_makes_the_task_partial(local, monkeypatch):
    install(monkeypatch, FakeLLM(verdicts={"C2": []}))
    data = output(["--quiet", "task"], code=3, input=json.dumps(
        {"claims": [{"id": "C1", "text": "GNNs dock molecules"},
                    {"id": "C2", "text": "Trade shaped GNNs", "stance": "neutral"}], "max_rounds": 2}))
    assert data["ok"] and not data["complete"] and data["command"] == "task"
    assert data["error"]["code"] == "no_citable_literature" and "C2" in data["error"]["message"]
    assert [(c["id"], c["stance"], c["status"]) for c in data["claims"]] == [
        ("C1", "support", "found"), ("C2", "neutral", "failed")]
    assert json.loads(Path(data["outputs"]["request"]).read_text())["claims"][1]["stance"] == "neutral"
    assert json.loads(Path(data["outputs"]["result"]).read_text()) == data


def test_paper_citable_for_two_claims_keeps_both_evidences(local, monkeypatch):
    install(monkeypatch, FakeLLM())
    data = output(["--json", "-q", "run", "GNNs dock molecules", "Docking uses graphs"])
    corpus = Corpus.model_validate_json(Path(data["corpus"]).read_text())
    w6 = next(p for p in corpus.papers if p.id == "W6")
    assert sorted(e.claim_id for e in w6.claim_evidence) == ["C1", "C2"]


@pytest.mark.parametrize("args", [["run"], ["run", "--file", "/nonexistent/claims.md"],
                                  ["run", "x", "--tier", "huge"], ["run", "x", "--stance", "maybe"],
                                  ["intent", "x"], ["build", "x"], ["agent", "x"]])
def test_invalid_or_removed_requests_are_one_json(local, args):
    data = output(["--json", *args], code=2)
    assert data["error"]["code"] == "invalid_input" and not local.scib_corpora_dir.exists()


def test_legacy_task_is_rejected_with_an_explanation(local):
    data = output(["task"], code=2, input=json.dumps({"prompt": "graph", "mode": "agent"}))
    assert data["error"]["code"] == "invalid_input" and "claims" in data["error"]["message"]
