# Bookworm 蠹

**Find citable literature for the claims in your manuscript, on its own or as a sub-agent.**

You give Bookworm claims, each with a preset stance: **support (支持)**, **oppose (反对)** or **neutral (中立)**. For each claim it derives search keywords with DeepSeek, searches Web of Science and OpenAlex, and reads every candidate's abstract to decide whether it can be cited for that stance. If nothing qualifies, the LLM revises the keywords, guided by the stance and by what earlier rounds found. After five rounds without a citable paper, the claim fails with **无法检索到可引用文献** (no citable literature found). The same service powers the terminal, a JSON task protocol and the Python API.

Formerly **SCIBooster**. Existing corpus files, legacy environment names and Obsidian notes stay readable. The distribution is named `bookworm-research`; the command and Python package are `bookworm`. Since protocol 2, claims are the only retrieval input: the prompt-driven `agent` / `pipeline` modes (intent parsing, tool-calling agent, snowballing) were removed.

## Install

For Claude Cowork and ChatGPT Work, see [Deploy the remote MCP server on Ubuntu](deploy/README.md).
For an existing deployment, see [Update the Ubuntu MCP server](deploy/README.md#update-an-existing-deployment).

Python 3.10+ on macOS or Linux.

```bash
python3 -m venv .venv
.venv/bin/python -m pip install -e '.[dev]'
cp .env.example .env
# Edit .env: set DEEPSEEK_API_KEY; optionally WOS_API_KEY and OPENALEX_API_KEY.
.venv/bin/bookworm doctor
```

`doctor` checks configuration locally, without exposing keys or contacting providers. It does **not** verify network connectivity, account permissions, or remaining API credit. OpenAlex access and limits depend on your account and the provider's current policy.

### Network access required for retrieval

**Run retrieval in a network-enabled environment from the first attempt.** `run` and `task` need outbound HTTPS access to DeepSeek and the literature providers: Web of Science (when configured) and OpenAlex. A successful `doctor` result only confirms local configuration; it does not mean these services are reachable.

When delegating from a shell-capable agent in a network-restricted sandbox, obtain the execution environment's network permission before the first `run` or `task`, and keep using that network-enabled context for later retrieval calls. Do not first run in a known network-blocked sandbox or repeatedly retry the same connection failure there. `--source openalex` still requires network access and does not bypass sandbox restrictions.

Connection and HTTP failures are reported as `upstream` errors (exit 69, or 3 once a partial result exists), never as `no_citable_literature`. Check network access and the provider's reported error before retrying: HTTP errors may also mean account, quota or rate-limit problems. Failed individual queries are listed in `warnings` with their HTTP status. Rerun a claim that failed with **无法检索到可引用文献** while its queries were failing, rather than reporting it as having no literature. Preserve the returned artifacts and report `complete: false` when retrieval is incomplete. Offline commands (`stats`, `export`, `deduplicate`, `traverse`, `obsidian`) need no network access.

Use `bookworm --home /path/to/workspace ...` or `BOOKWORM_HOME` to load that workspace's `.env` and resolve configured data directories. Otherwise the current directory is the workspace. Explicit input/output paths are relative to the caller's working directory. Environment variables override `.env`.

## Find citable sources for claims

```bash
bookworm run "Terrestrial laser scanning can estimate the carbon storage of individual trees"
bookworm run "点云可以用于三维景观可见性分析" --stance 中立 --years 2010-2026
bookworm run --file examples/claims.md
```

Claims come as arguments or as structured text (`--file`):

- **Text:** one claim per line. Markdown bullets or numbers are allowed, ids are optional (`C1: …` or `[C1] …`), and a stance tag can sit anywhere in the line: `[支持]` `[反对]` `[中立]` or `[support]` `[oppose]` `[neutral]`. Indented lines below a claim are its context; an indented `stance: oppose` / `立场：反对` line sets its stance. Lines starting with `#` are ignored.
- **JSON:** `["…", {"id": "C2", "text": "…", "context": "…", "stance": "oppose"}]`, or `{"stance": "neutral", "claims": [...]}`.

Claims without a tag take `--stance` (default `support`).

### Stances

The stance is the position the citation must take. It changes three things: the keyword goal, how keywords are revised after a failed round, and which verdicts count as citable. The abstract judge itself never sees the stance, so its verdicts are not bent towards the wanted answer.

| Stance | Citable verdicts | Keyword revision after a failed round |
| --- | --- | --- |
| support (支持) | `supports` | Narrow to the claim's exact setting and outcome if earlier hits were partial or contradicting; switch to the field's terminology if they were unrelated |
| oppose (反对) | `contradicts` | Keep working topic terms and add one counter-evidence facet (limitation*, fail*, "no significant", inconsistent, bias, competing explanation) |
| neutral (中立) | `supports`, `partial`, `contradicts` | Broaden: fewer facets, more general concepts, review terms, no evaluative words |

### The loop

The LLM intervenes at three points only:

1. **Keywords.** DeepSeek turns the claim and stance into English concept facets (ANDed), each with synonyms (ORed), plus plain keywords. Bookworm builds the WoS and OpenAlex queries from them deterministically.
2. **Judgement.** Hits from WoS (when configured; enriched via OpenAlex) and OpenAlex are deduplicated, filtered by year, ranked by BM25, and their **abstracts** are judged against the claim: `supports`, `partial`, `contradicts` or `unrelated`, with a 0-10 evidence score and a short evidence note. A paper is citable when its verdict matches the stance and its score reaches `--threshold` (default 6). Papers without an abstract are not judged.
3. **Revision.** If no abstract is citable, DeepSeek revises the keywords from each earlier round's queries, verdict counts and nearest papers, following the stance strategy above. Abstracts already judged are not re-sent.

After `--max-rounds` (default **5**) rounds without a citable paper, the claim fails with `NoCitableLiteratureError`: **无法检索到可引用文献** (code `no_citable_literature`). Service and network failures are reported as `upstream`, never as missing literature.

| Preset | Results per query and source | Abstracts judged per round | Citable papers kept per claim |
| --- | ---: | ---: | ---: |
| quick (default) | 20 | 20 | 5 |
| standard | 25 | 30 | 10 |
| deep | 60 | 50 | 20 |

`--max-per-claim` overrides the kept count. Token budgets (`--max-tokens`, default 100,000) are **observed limits**, not guaranteed billing caps: new LLM calls stop after recorded usage reaches the limit, but in-flight judging batches may exceed it. Request timeouts are per HTTP operation, not a whole-task deadline. WoS and OpenAlex have separate request limits.

## Delegate from another agent

Pass one JSON object via stdin or a file; `task` always returns one JSON line on stdout. Progress goes to stderr; `--quiet` suppresses it. Never interpolate claims into a shell command.

```bash
bookworm --quiet task examples/request.json
bookworm --json --quiet run --file /absolute/claims.md
bookworm --json schema
```

Minimal task input:

```json
{"protocol_version":"2","claims":["…",{"id":"C2","text":"…","stance":"oppose"}],"stance":"support","source":"auto","tier":"quick","max_rounds":5}
```

Unknown fields and invalid options are rejected before retrieval. Protocol 1 requests (`prompt` without `claims`, `mode`, `seeds`, `corpus`, `max_steps`, `max_papers`) are rejected with an explanation. `bookworm schema` includes the request and result schemas. See [SKILL.md](SKILL.md) for the delegation workflow and [examples/delegate.py](examples/delegate.py) for safe subprocess invocation.

A run result contains `ok`, `complete`, `stop_reason`, `error`, absolute artifact paths, `claims` (per claim: stance, status `found` / `failed` / `not_attempted`, rounds used, last keywords, and citable papers with verdict, score and evidence), `summary`, `warnings` and per-run `usage`. **`ok: true` means a result was produced; only `complete: true` means every claim found a citable paper.** It never guarantees exhaustive coverage.

| Exit code | Meaning | Caller action |
| --- | --- | --- |
| 0 | Every claim found citable literature | Read warnings and inspect results |
| 2 | Invalid input / missing configuration | Correct the request or configuration |
| 3 | Partial result: some claims failed, or the budget ran out | Use the returned paths; report failed claims |
| 4 | No claim found citable literature (无法检索到可引用文献) | The run is saved; reword claims, change stance or widen years |
| 69 | Upstream failure before a usable result | Check service/network configuration |
| 75 | Workspace busy | Retry after its active retrieval ends |
| 130 | Interrupted | Recover from the returned corpus/checkpoint |
| 1 | Internal failure | Inspect the run and report the error |

Errors return `ok: false` and a typed `error`; for exit 4 the error JSON also carries `run_dir`, `corpus`, `outputs`, `claims` and `usage`. CLI parse errors also follow this protocol in JSON mode. `--help` is human-readable. Signal termination is handled as interruption where possible; SIGKILL cannot produce a final stdout response.

## Python API

```python
from bookworm import service
from bookworm.config import configure
from bookworm.errors import NoCitableLiteratureError

configure('/path/to/workspace')
try:
    result = service.run({'claims': ['…', {'text': '…', 'stance': 'oppose'}], 'source': 'openalex'})
    print(result.model_dump_json())
except NoCitableLiteratureError as exc:   # 无法检索到可引用文献
    print(exc, exc.result.run_dir)
```

The service never prints; pass `log=callback` for progress. Invalid requests/configuration raise typed exceptions or Pydantic validation errors. A failure after checkpoint creation returns an explicit partial `RunResult`. `bookworm.pipeline.claims.search_claim` runs the loop for one claim and raises `NoCitableLiteratureError` (with the per-round `report`). Run one CLI process per delegated task; retrievals sharing a workspace are serialized by a file lock. Configuration selection is process-wide, so use separate processes for different workspaces.

## Outputs and recovery

Each run has its own directory under `artifacts/runs/`:

| File | Purpose |
| --- | --- |
| `corpus.json` | Citable papers with `claim_evidence` (claim, stance, verdict, score, evidence, round), citation edges, version snapshots, and `meta.claims` (every round's keywords, queries, verdict counts) |
| `corpus.bib`, `corpus.ris`, `corpus.csv` | Reference manager / spreadsheet exports |
| `request.json`, `result.json` | Recorded input and structured output |
| `checkpoint.json` | Recoverable state, saved after each claim |
| `trace.jsonl` | API events, one `claim_round` event per round, and usage; no API keys |
| `.bookworm-run.json` | Running / completed / incomplete status |
| `obsidian/` | Optional paper notes, a Base table, Graph-view colours, and an overview listing each claim with its citable papers |

**Earlier runs are never automatically deleted.** Failed and interrupted runs retain their cache and checkpoints. `run`/`task` keep the HTTP cache unless `--clear-cache` is given. `artifacts/archive/` and existing research materials remain outside the runtime lifecycle.

## Other commands

```bash
bookworm stats path/to/corpus.json
bookworm export path/to/corpus.json --format ris --min-score 7
bookworm deduplicate path/to/corpus.json --out new-directory --no-obsidian
bookworm traverse path/to/corpus.json --start W2741809807 --direction refs
bookworm obsidian path/to/corpus.json --vault /path/to/vault
bookworm eval path/to/corpus.json --gold 'survey DOI'
```

`stats`, `export`, `deduplicate`, `traverse` and `obsidian` work offline without keys, including on corpora built by earlier releases. Obsidian exports preserve text below the generated notes delimiter, including legacy SCIBooster notes.

## Architecture and development

- `bookworm/cli.py`: option parsing, human rendering and the one-line JSON protocol.
- `bookworm/requests.py`, `service.py`: validated task input, orchestration and result models.
- `bookworm/pipeline/claims.py`: the claim loop (keywords, search, judgement, stance-guided revision); `query.py`, `enrich.py`, `screen.py`, `relations.py`, `seeds.py`: WoS query repair, OpenAlex enrichment, BM25 ranking, citation edges and identifier resolution.
- `bookworm/sources/`, `llm/`: provider clients, cache, centralized prompts and accounting.
- `models.py`, `store.py`, `dedup.py`: corpus schema, persistence and conservative version merging.
- `runtime.py`, `persistence.py`, `trace.py`: locking, atomic writes, checkpoints and audit events.
- `obsidian.py`: offline Obsidian notes, Base table and Graph-view colour export.

```bash
python -m pytest -q
ruff check bookworm tests/unit
python -m build
```

Offline tests cover the claim loop with fake providers, stances, protocol errors, interruption, budgets, data integrity, deduplication, reference and Obsidian export. CI builds and installs the wheel as well.

## Limits

Judgements use titles and abstracts, not full text: a paper whose abstract is silent on the claim is not found citable even if its body supports it, and a citable verdict still needs checking against the full paper before you cite it. Papers without an abstract are never judged. Keyword search favours English terminology; Chinese-language literature may be underrepresented. A failed claim means no abstract qualified within the searched rounds, not that no such literature exists. Unknown publication years are retained with a warning. Metadata version matching is conservative and leaves uncertain matches for review. Citation edges come from OpenAlex.
