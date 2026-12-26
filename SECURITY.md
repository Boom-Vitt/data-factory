# Security

NoseKnows holds private notes and conversations, so reports are taken seriously. รายงานเป็นภาษาไทยได้

**Report it privately**: open the [Security tab](https://github.com/Boom-Vitt/noseknows/security) and choose *Report a vulnerability*. If that button is not there, open an issue that says only that you found a security problem, with no details, and we will arrange a private way to talk.

Please leave real notes, conversations and tokens out of the report.

Only the newest code on `main` gets fixes.

Especially worth reporting:

- A token on `mcp --http` reaching notes outside its scopes, or a request getting in without a token
- A web page reading or changing anything through the local servers
- Text leaving the computer without `--yes`
- Something in a note or transcript that runs code

Known limits, not vulnerabilities: scopes do not protect against programs on your own computer, and `[REDACTED]` only catches common secret shapes.

## PanyaForge Beyond-Paper Security Architecture (Phases 21–38)

PanyaForge layers fail-closed network, token, parser, and filesystem defenses across the HTTP server, MCP surface, and local workspace watchers:

- **Fail-closed VPS binding & path normalization**: Remote (non-loopback) binding requires both `PANYAFORGE_TOKEN` and `PANYAFORGE_ALLOW_REMOTE_BIND=1`, failing closed if either is unset. HTTP routing normalizes double-slash paths before auth and scope checks to prevent route-matching bypasses.
- **Scoped `ReadOnly` / `ReadWrite` guest tokens**: Enforced uniformly across HTTP endpoints, 60 MCP tools, 27 resources, and 19 prompts. `ReadOnly` guests are guaranteed zero disk writes; scope validation rejects empty scopes, wildcards, and Unicode BiDi controls; MCP stdio framing is bounded to 2 MiB. See [docs/VPS_AND_GUEST_TOKENS.md](docs/VPS_AND_GUEST_TOKENS.md) for deployment and token setup.
- **Hardening & verification**:
  - **Secret redaction**: Common secret patterns are redacted across outputs and error messages.
  - **SSRF guard**: Outbound requests block cloud metadata (`169.254.169.254`), `6to4` and `Teredo` IPv6 transition ranges, and CRLF injection.
  - **Watcher filesystem safety**: Symlink-escape prevention paired with TOCTOU `(dev, ino)` identity checks.
  - **Parser, Unicode & XSS defenses**: SPDX parsing bounded at `MAX_SPDX_DEPTH = 32`; BiDi/ZWSP verifier checks and frontmatter sanitization; `U+2028`/`U+2029` escaping for XSS defense.
  - **Penetration test suite**: Verified via `tests/security_penetration_tests.rs`.
