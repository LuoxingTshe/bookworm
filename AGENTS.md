# Bookworm 蠹

Bookworm finds citable literature for claims (each with a support / oppose / neutral stance), on its own or as a sub-agent for shell-capable agents.

## Delegated retrieval

Read [SKILL.md](SKILL.md). Prefer `bookworm --quiet task request.json` or `bookworm --json --quiet run "claim" --stance support`.
Use `--home /absolute/workspace` when the caller's working directory differs from the configured workspace.
Run `doctor` before the first retrieval; never print `.env` or API keys. Use the default quick budget unless the user requests a wider search.
Pass `{"claims": [...], "stance": "support"}`; keep the user's stance per claim and never weaken a claim or switch its stance to obtain a result.
Report `complete`, artifact paths, each claim's stance and status, citable papers with verdict and evidence, `no_citable_literature` failures verbatim, all warnings and usage. A partial result is not a completed search. Never delete research artifacts as part of a retrieval task.

## Code changes

Keep CLI commands thin; place orchestration and typed results in `bookworm/service.py` and register result models in `RESULT_MODELS`.
Validate task input with `ResearchRequest` (protocol 2, claims only); keep new corpus/result fields backwards-compatible with defaults so older corpora stay readable.
Keep LLM prompts, including the per-stance goals and revision strategies, in `bookworm/llm/prompts.py`. The claim loop lives in `pipeline/claims.py`; reuse `pipeline/` and `sources/`. The abstract judge must stay stance-blind.
Preserve one-line JSON stdout on success, partial completion and invalid input. Keep progress on stderr and credentials out of responses/traces.
Use atomic writes for recoverable state and never prune old runs implicitly.
Before publishing run Python tests, Ruff, Node layout tests and a wheel build/install smoke test. Offline tests must not call live APIs.
