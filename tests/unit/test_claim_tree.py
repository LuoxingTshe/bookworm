"""Claim trees: shape validation, leaves as search claims, and assessments rolled up from leaf outcomes."""
import json
from pathlib import Path

import pytest
from pydantic import ValidationError

from bookworm.models import MAX_TREE_LEAVES, ClaimTree, LeafOutcome
from bookworm.requests import ResearchRequest

EXAMPLE = Path(__file__).resolve().parents[2] / "examples" / "claim_tree.json"


def leaf(id, *outcomes, **kw):
    return {"id": id, "text": f"claim {id}", "outcomes": [o.model_dump() for o in outcomes], **kw}


def found(stance="support"):
    return LeafOutcome(stance=stance, status="found", citable=["W1"])


def failed(stance="support"):
    return LeafOutcome(stance=stance, status="failed", rounds=5)


def tree(*children, combine="all", **root):
    return ClaimTree.model_validate({"root": {"id": "R", "text": "main claim", "combine": combine,
                                              "children": list(children), **root}})


# ---------- the example file ----------
def test_example_round_trips_and_its_stored_assessments_match_the_rollup():
    data = json.loads(EXAMPLE.read_text(encoding="utf-8"))
    example = ClaimTree.model_validate(data)
    stored = {i: n.assessment for i, n in example.nodes().items()}
    assert {i: n.assessment for i, n in example.rollup().nodes().items()} == stored
    assert stored == {"R": "partial", "C1": "unfound", "C2": "unfound", "C3": "supported"}
    assert ClaimTree.model_validate_json(example.model_dump_json()) == example
    assert example.root.original == "景观设计不适合当代年轻人。" and example.root.alternatives


def test_point_cloud_tree_with_every_leaf_found_is_supported():
    t = tree(leaf("C1", found()), leaf("C2", found()), leaf("C3", found())).rollup()
    assert t.root.assessment == "supported"


# ---------- leaves become claims ----------
def test_leaf_claims_carry_the_ancestor_chain_role_and_stance_and_pass_request_validation():
    t = tree(leaf("C1", role="economic return"),
             {"id": "B", "text": "branch", "children": [leaf("B1", stance="反对", context="AEC firms"), leaf("B2")]})
    claims = t.leaf_claims()
    assert [c.id for c in claims] == ["C1", "B1", "B2"]
    assert claims[0].context == "Sub-claim of: main claim (economic return)."
    assert claims[1].context == "Sub-claim of: main claim > branch. AEC firms" and claims[1].stance == "oppose"
    request = ResearchRequest.model_validate({"claims": [c.model_dump() for c in claims]})
    assert [c.id for c in request.claims] == ["C1", "B1", "B2"]


def test_dropped_branches_are_not_searched_or_counted():
    t = tree(leaf("C1", found()), {"id": "B", "text": "branch", "decision": "drop",
                                   "children": [leaf("B1", failed()), leaf("B2", failed())]}).rollup()
    assert [c.id for c in t.leaf_claims()] == ["C1"]
    assert len(t.leaf_claims(include_decided=True)) == 3
    assert t.root.assessment == "supported" and t.nodes()["B"].assessment == "unfound"


# ---------- rollup ----------
@pytest.mark.parametrize("outcomes, expected", [
    ((), "pending"),
    ((found(),), "supported"),
    ((failed(),), "unfound"),
    ((found(), found("oppose")), "contested"),
    ((failed(), found("oppose")), "contradicted"),
    ((found("neutral"),), "addressed"),
    ((failed(), found()), "supported"),  # a later search found what an earlier one missed
    ((LeafOutcome(status="not_attempted"),), "pending"),
])
def test_leaf_assessment(outcomes, expected):
    t = tree(leaf("C1", *outcomes), leaf("C2")).rollup()
    assert t.nodes()["C1"].assessment == expected


@pytest.mark.parametrize("combine, left, right, expected", [
    ("all", found(), found(), "supported"),
    ("all", found(), failed(), "partial"),
    ("all", failed(), failed(), "unfound"),
    ("all", found(), None, "pending"),
    ("all", found(), found("oppose"), "contested"),
    ("any", failed(), found(), "supported"),
    ("any", failed(), None, "pending"),
    ("any", failed(), failed(), "unfound"),
])
def test_internal_nodes_combine_their_children(combine, left, right, expected):
    t = tree(leaf("C1", left), leaf("C2", *([right] if right else [])), combine=combine).rollup()
    assert t.root.assessment == expected


def test_rollup_recomputes_a_stale_assessment():
    t = tree(leaf("C1", failed(), assessment="supported"), leaf("C2", failed())).rollup()
    assert t.root.assessment == "unfound" and t.nodes()["C1"].assessment == "unfound"


def test_only_the_researcher_declares_a_gap_and_the_decision_leaves_the_assessment_alone():
    t = tree(leaf("C1", failed(), decision="gap", note="few studies"),
             leaf("C2", failed(), decision="retrieval_limit", note="ASLA surveys are not indexed")).rollup()
    assert t.root.assessment == "unfound"
    assert [n.decision for n in t.root.children] == ["gap", "retrieval_limit"]
    assert all(n.assessment != "gap" for n in t.nodes().values())


def test_the_program_cannot_store_gap_as_an_assessment():
    with pytest.raises(ValidationError):
        tree(leaf("C1", failed(), assessment="gap"), leaf("C2"))


# ---------- shape ----------
@pytest.mark.parametrize("children, message", [
    ([leaf("C1"), leaf("C1")], "unique"),
    ([leaf("C1")], "one child"),
    ([], "at least two"),
    ([leaf("C1"), {"id": "B", "text": "b", "outcomes": [found().model_dump()],
                   "children": [leaf("B1"), leaf("B2")]}], "only its leaves"),
    ([leaf(f"C{i}") for i in range(MAX_TREE_LEAVES + 1)], "at most"),
])
def test_invalid_shapes_are_rejected(children, message):
    with pytest.raises(ValidationError, match=message):
        tree(*children)


def test_depth_is_limited():
    def chain(depth):
        if depth == 1:
            return leaf(f"L{depth}")
        return {"id": f"N{depth}", "text": "n", "children": [chain(depth - 1), leaf(f"S{depth}")]}
    tree(chain(2), leaf("X"))  # root > branch > leaf = depth 3
    with pytest.raises(ValidationError, match="deeper"):
        tree(chain(3), leaf("X"))


def test_unknown_stance_is_rejected():
    with pytest.raises(ValidationError, match="unknown stance"):
        tree(leaf("C1", stance="maybe"), leaf("C2"))


def test_twenty_leaves_are_allowed():
    tree(*[leaf(f"C{i}") for i in range(MAX_TREE_LEAVES)])
