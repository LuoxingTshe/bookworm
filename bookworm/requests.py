"""Versioned task input shared by CLI, stdin delegation and the Python API.

Protocol 2 is claim-driven only. Protocol 1 requests (a research prompt run by the intent-driven agent or
pipeline) are rejected with an explanation instead of a bare schema error.
"""
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from .models import Claim, Stance, normalize_claims, parse_stance

PROTOCOL_VERSION = "2"
_LEGACY_FIELDS = {"mode", "seeds", "corpus", "max_steps", "max_papers"}


class ResearchRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    protocol_version: Literal["2"] = PROTOCOL_VERSION
    claims: list[Claim] = Field(min_length=1)
    stance: Stance = "support"  # preset stance for claims that do not set their own: support / oppose / neutral
    prompt: str | None = None  # optional overall research context recorded with the run
    source: Literal["auto", "wos", "openalex"] = "auto"
    tier: Literal["quick", "standard", "deep"] = "quick"
    years: tuple[int | None, int | None] = (None, None)
    out: Path | None = None
    max_rounds: int = Field(5, ge=1, le=20)  # keyword rounds per claim before "无法检索到可引用文献"
    max_per_claim: int | None = Field(None, ge=1, le=100)  # citable papers kept per claim [tier]
    max_tokens: int = Field(100000, ge=1)
    threshold: float = Field(6, ge=0, le=10)  # minimum evidence score of a stance-matching verdict
    obsidian: bool = False
    top: int = Field(10, ge=0, le=100)

    @model_validator(mode="before")
    @classmethod
    def legacy_protocol(cls, data):
        if not isinstance(data, dict):
            return data
        legacy = sorted(_LEGACY_FIELDS & set(data))
        if str(data.get("protocol_version", PROTOCOL_VERSION)) == "1" or legacy or ("prompt" in data and "claims" not in data):
            detail = f" (fields: {', '.join(legacy)})" if legacy else ""
            raise ValueError("prompt-driven agent/pipeline requests (protocol 1) were removed; send claims with "
                             f"protocol_version 2, e.g. {{\"claims\": [\"...\"], \"stance\": \"support\"}}{detail}")
        claims = data.get("claims")
        if claims is not None:
            try:
                stance = parse_stance(data.get("stance")) or "support"
            except ValueError:
                return data  # reported by the stance field
            data = {**data, "claims": normalize_claims(claims, stance)}
        return data

    @field_validator("stance", mode="before")
    @classmethod
    def canonical_stance(cls, value):
        return parse_stance(value) or "support"

    @field_validator("prompt")
    @classmethod
    def nonblank_prompt(cls, value):
        if value is None:
            return None
        return value.strip() or None

    @field_validator("years")
    @classmethod
    def valid_years(cls, value):
        start, end = value
        if any(y is not None and not 1 <= y <= 9999 for y in value):
            raise ValueError("years must be between 1 and 9999")
        if start is not None and end is not None and start > end:
            raise ValueError("year range starts after it ends")
        return value
