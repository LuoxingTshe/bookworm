# Run Bookworm for Claude Cowork and ChatGPT Work

One Ubuntu host serves both clients at a public HTTPS URL, for example `https://books.example.org/mcp`. Bookworm listens on loopback port 8000. A reverse proxy terminates TLS and preserves the original Host header. The server accepts one configured user from an external OAuth authorization server. Both client registrations must resolve to this user's subject.

## Install

From the repository root on Ubuntu with Python 3.10+ and the venv package installed, run

```sh
sudo install -d /opt/bookworm /etc/bookworm
sudo python3 -m venv /opt/bookworm/venv
sudo /opt/bookworm/venv/bin/pip install '.[mcp]'
sudo install -m 0644 deploy/bookworm-mcp.service /etc/systemd/system/
sudo touch /etc/bookworm/mcp.env
sudo chmod 0600 /etc/bookworm/mcp.env
sudoedit /etc/bookworm/mcp.env
```

Set these variables in the environment file. Replace the example values with values from your identity provider and deployment.

```ini
BOOKWORM_MCP_URL=https://books.example.org/mcp
BOOKWORM_MCP_ISSUER=https://login.example.org/realms/bookworm
BOOKWORM_MCP_INTROSPECTION_URL=https://login.example.org/realms/bookworm/protocol/openid-connect/token/introspect
BOOKWORM_MCP_CLIENT_ID=bookworm-resource-server
BOOKWORM_MCP_CLIENT_SECRET=<introspection-client-secret>
BOOKWORM_MCP_SUBJECT=<your-subject-at-this-issuer>
DEEPSEEK_API_KEY=<your-provider-key>
OPENALEX_API_KEY=<your-provider-key>
```

Configure `WOS_API_KEY` to enable Web of Science. Allow outbound HTTPS to the identity provider and the selected literature and model providers. Research artifacts and cache live under `/var/lib/bookworm/artifacts`.

## OAuth and HTTPS

Configure the authorization server to publish its discovery metadata, allow the authorization-code flow with PKCE S256, and issue the `bookworm:search` scope for the exact public MCP URL as audience. Register Claude and ChatGPT as separate OAuth clients or use a registration method supported by both the client and your provider. Allow each client's exact redirect URL from its connection setup. Enable refresh tokens for persistent connections. The introspection credentials above belong to Bookworm and stay on the server.

Bookworm uses RFC 7662 token introspection with client-secret Basic authentication. For a valid access token, the provider must return `active: true`, the configured `sub`, an `aud` string or list containing the public URL, an integer `exp`, the calling `client_id`, and a space-separated `scope` containing `bookworm:search`. If the response includes `iss`, it must match the configured issuer. Confirm your provider supports these fields and returns the configured subject for both clients.

For Caddy, add the following site to its configuration, substitute your domain, point DNS to the host, and reload the proxy. Expose HTTPS on port 443 and allow certificate issuance for the domain.

```caddyfile
books.example.org {
    reverse_proxy 127.0.0.1:8000
}
```

```sh
sudo systemctl daemon-reload
sudo systemctl enable --now bookworm-mcp
curl -i https://books.example.org/.well-known/oauth-protected-resource/mcp
curl -i -X POST https://books.example.org/mcp
```

The metadata request should return 200 with the configured resource and issuer. The unauthenticated POST should return 401 with a Bearer challenge. For startup failures inspect `journalctl -u bookworm-mcp`.

## Connect and test

In Claude Cowork, add a custom web connector from Connectors. In ChatGPT, add a custom MCP server from Plugins and install the resulting plugin in Work. Supply the same endpoint URL to each and sign in. The workspace must permit custom tools that create research artifacts. The tool advertises this side effect. See the [Claude connection guide](https://support.claude.com/en/articles/11175166-get-started-with-custom-connectors-using-remote-mcp) and [ChatGPT connection guide](https://help.openai.com/en/articles/12584461-connecting-custom-mcp-servers-in-chatgpt).

Select Bookworm in each client and ask it to find papers supporting one claim, using the quick tier. The tool name is `search_claims`. An example argument object is

```json
{"request":{"claims":[{"text":"Tree canopy reduces daytime land surface temperature","stance":"support"}]}}
```

The result includes evidence, verdicts, DOI when available, warnings, usage, completion status and server-relative artifact names under the run ID. Inspect `complete` even when `ok` is true. The request waits for retrieval to finish. If the client times out, check the run directory before retrying because the server can still be working. Retrievals sharing the results directory use the existing nonblocking lock and report `busy` on contention.

## Update an existing deployment

Use a persistent checkout on Ubuntu so you can update it after a reboot. If your previous checkout is under `/tmp`, clone the repository once into your home directory.

```sh
mkdir -p "$HOME/src"
git clone https://github.com/LuoxingTshe/bookworm.git "$HOME/src/bookworm"
```

After pushing an update to GitHub, run the following from the Ubuntu host. If you already keep the checkout elsewhere, use that directory in the first command.

```sh
cd "$HOME/src/bookworm" &&
git switch main &&
git pull --ff-only origin main &&
git rev-parse --short HEAD &&
sudo /opt/bookworm/venv/bin/python -m pip install --upgrade '.[mcp]' &&
sudo /opt/bookworm/venv/bin/python -m pip check &&
sudo systemctl restart bookworm-mcp
```

The install uses the virtual environment that systemd already runs. Keep the deployment settings in `/etc/bookworm/mcp.env` and the research data in `/var/lib/bookworm`. If an update requires a change to the systemd unit, review it, install the updated unit in `/etc/systemd/system/`, and run `sudo systemctl daemon-reload` before restarting the service.

Check the endpoint after restart. Substitute your own public hostname.

```sh
curl -fsS --retry 5 --retry-delay 1 --max-time 10 \
  https://books.example.org/.well-known/oauth-protected-resource/mcp
curl -i --max-time 10 -X POST https://books.example.org/mcp
```

Expect the OAuth metadata followed by a `401` Bearer challenge for the unauthenticated request. Run a quick `search_claims` call from a connected client to verify retrieval. If the update changes the MCP tool names or parameters, refresh the tool list in the client before testing.
