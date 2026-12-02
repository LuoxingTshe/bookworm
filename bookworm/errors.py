"""Error taxonomy shared by the service layer and the CLI.

Each error carries a stable `code` (reported in `--json` output) and a process exit code, so a calling
agent can branch on the failure kind without parsing messages. They subclass the builtin exception
they replace, so existing `except RuntimeError` / `except ValueError` callers keep working.
"""

from __future__ import annotations


class BookwormError(Exception):
    code = "error"
    exit_code = 1


class ConfigError(BookwormError, RuntimeError):
    """Missing API key or other environment problem: fix .env, not the request."""

    code = "config"
    exit_code = 2


class InputError(BookwormError, ValueError):
    """The request itself is invalid (bad option value, output path not new, unresolvable gold set)."""

    code = "invalid_input"
    exit_code = 2


class BusyError(BookwormError, RuntimeError):
    """Another retrieval holds the results directory lock; retry later."""

    code = "busy"
    exit_code = 75  # EX_TEMPFAIL


class BudgetError(BookwormError):
    """An observed token or request budget is exhausted."""

    code = "budget"
    exit_code = 3


class UpstreamError(BookwormError, RuntimeError):
    """A retrieval or model service could not complete the operation."""

    code = "upstream"
    exit_code = 69


class NoCitableLiteratureError(BookwormError, RuntimeError):
    """Claim-driven retrieval exhausted its keyword revisions without finding an abstract that supports the claim."""

    code = "no_citable_literature"
    exit_code = 4
    MESSAGE = "无法检索到可引用文献"

    def __init__(self, claim_ids: list[str] | str | None = None, rounds: int | None = None):
        self.claim_ids = [claim_ids] if isinstance(claim_ids, str) else list(claim_ids or [])
        self.rounds = rounds
        detail = []
        if self.claim_ids:
            detail.append("claim " + ", ".join(self.claim_ids))
        if rounds is not None:
            detail.append(f"{rounds} 轮关键词修订后")
        super().__init__(self.MESSAGE + (f"（{'；'.join(detail)}）" if detail else ""))


