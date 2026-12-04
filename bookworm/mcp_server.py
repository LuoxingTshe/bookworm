"""Bookworm's authenticated Streamable HTTP endpoint for remote MCP clients."""
import argparse
import asyncio
import time
from typing import Literal
from urllib.parse import urlsplit

import httpx
from mcp.server.auth.provider import AccessToken
from mcp.server.auth.settings import AuthSettings
from mcp.server.fastmcp import FastMCP
from mcp.server.transport_security import TransportSecuritySettings
from mcp.types import ToolAnnotations
from pydantic import BaseModel, ConfigDict, Field, SecretStr, ValidationError, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

from . import service
from .config import workspace
from .models import MAX_CLAIMS, Stance
from .requests import ResearchRequest

SCOPE = "bookworm:search"


class RemoteSettings(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="BOOKWORM_MCP_", extra="ignore", env_file_encoding="utf-8")
    url: str
    issuer: str
    introspection_url: str
    client_id: str = Field(min_length=1)
    client_secret: SecretStr = Field(min_length=1)
    subject: str = Field(min_length=1)

    @field_validator("url", "issuer", "introspection_url")
    @classmethod
    def https_url(cls, value, info):
        parts = urlsplit(value)
        if (parts.scheme != "https" or not parts.hostname or parts.username is not None
                or parts.query or parts.fragment):
            raise ValueError("expected an absolute HTTPS URL")
        if info.field_name == "url" and parts.path != "/mcp":
            raise ValueError("the public endpoint path must be /mcp")
        return value


class TokenVerifier:
    """Validate opaque or JWT access tokens via the issuer's RFC 7662 endpoint."""
    def __init__(self, settings: RemoteSettings):
        self.settings = settings

    async def verify_token(self, token: str) -> AccessToken | None:
        cfg = self.settings
        try:
            async with httpx.AsyncClient(timeout=10) as client:
                response = await client.post(cfg.introspection_url, data={"token": token},
                                             auth=(cfg.client_id, cfg.client_secret.get_secret_value()))
                response.raise_for_status()
                data = response.json()
        except (httpx.HTTPError, ValueError):
            return None
        if not isinstance(data, dict) or data.get("active") is not True or data.get("sub") != cfg.subject:
            return None
        audience = data.get("aud")
        audiences = audience if isinstance(audience, list) else [audience]
        expires = data.get("exp")
        if (cfg.url not in audiences or data.get("iss", cfg.issuer) != cfg.issuer
                or type(expires) is not int or expires <= time.time()):
            return None
        client_id, scope = data.get("client_id"), data.get("scope")
        if not isinstance(client_id, str) or not client_id or not isinstance(scope, str):
            return None
        return AccessToken(token=token, client_id=client_id, scopes=scope.split(), expires_at=expires,
                           resource=cfg.url, subject=cfg.subject)


class RemoteClaim(BaseModel):
    model_config = ConfigDict(extra="forbid")
    text: str
    id: str | None = None
    context: str | None = None
    stance: Stance | None = None


class SearchInput(BaseModel):
    model_config = ConfigDict(extra="forbid")
    claims: list[str | RemoteClaim] = Field(min_length=1, max_length=MAX_CLAIMS)
    stance: Stance = "support"
    source: Literal["auto", "openalex", "wos"] = "auto"
    tier: Literal["quick", "standard", "deep"] = "quick"


def create_server(cfg: RemoteSettings, port: int = 8000) -> FastMCP:
    authority = urlsplit(cfg.url).netloc
    server = FastMCP("Bookworm", host="127.0.0.1", port=port, stateless_http=True, json_response=True,
                     auth=AuthSettings(issuer_url=cfg.issuer, resource_server_url=cfg.url,
                                       validate_token_resource=True, required_scopes=[SCOPE]),
                     token_verifier=TokenVerifier(cfg),
                     transport_security=TransportSecuritySettings(enable_dns_rebinding_protection=True,
                         allowed_hosts=[authority], allowed_origins=[f"https://{authority}"]))

    @server.tool(annotations=ToolAnnotations(readOnlyHint=False, destructiveHint=False, openWorldHint=True))
    async def search_claims(request: SearchInput) -> service.SearchResult:
        """Find citable papers by claim and stance. Use quick unless asked for a wider search.

        Inspect complete, warnings and each claim's verdict and evidence. Artifacts are saved on the server.
        """
        try:
            validated = ResearchRequest.model_validate(request.model_dump(exclude_none=True))
        except ValidationError as exc:
            code, message, _ = service.describe_error(exc)
            return service.SearchResult(command="search_claims", ok=False, stop_reason=code,
                                        error={"code": code, "message": message})
        return await asyncio.to_thread(service.search_claims, validated)

    return server


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=8000, help="loopback port behind the HTTPS proxy")
    args = parser.parse_args()
    try:
        cfg = RemoteSettings(_env_file=workspace() / ".env")
    except ValidationError as exc:
        fields = ", ".join("BOOKWORM_MCP_" + str(e["loc"][0]).upper() for e in exc.errors(include_input=False))
        parser.error("check configuration for " + fields)
    create_server(cfg, args.port).run(transport="streamable-http")
