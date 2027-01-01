# Browser infrastructure

Read the repository `AGENTS.md` first. This is the headless-Chromium service AI agents use to
search the web and read pages as text. Its HTTP contract — every route and type — lives in
`server/types.ts`; read that before changing behavior, and keep it in sync with whatever calls
it (the Conductor's `browser` toolset).

## What it is

- A small Bun HTTP server (`server/main.ts`; `handler.ts`, `pool.ts`, `session.ts`,
  `policy.ts`, `extract.ts`, `search.ts`, `bot-check.ts`) in a container built on Microsoft's pinned Playwright image (bundled
  Chromium), same pin-by-digest approach as the other services' base images.
- One Chromium instance serves every session. A session is its own browser context (cookies,
  storage, history) with one page; up to the configured `pool.maxSessions` run at once, more wait their turn
  (FIFO, up to 120s, then `503 busy`). Everything lives in memory only — closing a session loses
  it, nothing is written to `data/` but `api.token`.
- Actions on one session run one at a time, in arrival order (a per-session promise chain);
  different sessions run fully in parallel, each with its own Chromium context.
- Chromium itself starts lazily (first session) and stops after 5 minutes with no sessions open;
  if it crashes or disconnects, every session is dropped and it relaunches on next use.

## Isolation

- **Network**: `compose.yaml` puts this service on its own Docker network (`egress`), not the
  project's default one, so it cannot reach comfyui or other services even if something in it were
  compromised. It still reaches the public internet to browse.
- **URL policy** (`server/policy.ts`, pure functions, unit-tested): only `http`/`https`; blocks
  `localhost` and the `.localhost`/`.local`/`.internal`/`.lan`/`.home.arpa` suffixes; blocks IP
  literals that are loopback, private (RFC1918), link-local, CGNAT, `0.0.0.0/8`,
  multicast/reserved, or their IPv6 equivalents, including IPv4-mapped forms. Hostnames are
  resolved with `Node DNS resolution` and blocked if any address is blocked (cached ~60s); a DNS
  failure is not itself a block — navigation is left to fail naturally. Enforced before every
  top-level navigation **and** on every request a page makes (`context.route`), so a page cannot
  reach an internal address via a redirect or a subresource either. Images, media and fonts are
  always aborted (text only, faster). The policy function is injectable (`createServer`'s
  `policy` option), so tests can allow a local fixture server while every other rule stays in
  force; production always uses the no-allowlist `strictUrlPolicy`.
- **No downloads** (`acceptDownloads: false`), no service workers, no logins or saved state
  carried between sessions — each session's context is fresh and is gone when it closes.
- Container hardening (`compose.yaml`): read-only root filesystem, every Linux capability
  dropped, `no-new-privileges`, non-root user, RAM-only `/tmp` for Chromium's profiles. The
  Dockerfile's `bun run` uses `-A` (all permissions) rather than a scoped list — see the comment
  there: playwright-core's own Chromium-channel resolution probes `/proc/sys/fs/binfmt_misc/...`
  through Node's `fs` compat layer merely by being imported, and Bun gates any access to `/proc`
  behind the blanket "all" permission regardless of how `--allow-read` is scoped. The container's
  isolation comes from the points above, not from Bun's own permission flags.
- **Untrusted content**: whatever a page's text contains is data for the agent to read, not
  instructions — the Conductor's browser toolset tells its model to treat it as information only.

## Search and ordinary-browser behavior

- `search` tries the engines in `search.engines` order in `infrastructure/configuration/services/browser/policy.json` (default `duckduckgo,bing`;
  `server/search.ts`, one URL builder + HTML parser per engine). An engine that refuses (error
  status, bot check) or shows no results hands over to the next; DuckDuckGo often turns automated
  visitors away, Bing usually answers. A search API engine (with a key) would be the dependable
  option if both start refusing.
- The browser presents itself as what it is, an ordinary Chromium: the full browser in new
  headless mode (`channel: 'chromium'`, not the stripped headless shell), its own user agent with
  "Headless" removed (real version and platform), `en-US`, a desktop viewport. Page loads on one
  site are spaced at least 1s apart across all sessions (`pace`).
- Bot checks are never worked around. `server/bot-check.ts` recognizes Cloudflare challenges,
  CAPTCHA widgets on short pages, and challenge titles; `open`/`click`/`type`/`back` then answer
  `403 bot_check` ("try another source") and `search` moves to its next engine. No stealth
  plugins, fingerprint spoofing, CAPTCHA solving or proxy rotation.

## Concurrency model

- `server/pool.ts`: the one Chromium instance, a FIFO semaphore for session slots, and each
  session's record (context, page, cached page text, idle timer). `server/session.ts`: the
  actions (open/read/find/click/type/back/search) built on top of it, each run through
  `serialize()` so two actions on the same session never overlap.
- A session closes on `DELETE /sessions/:id`, or after 10 minutes unused.

## Running and validation

- Conductor starts this managed worker after the foundation (`bun run up`: Traefik,
  Conductor) is healthy, reached at `<gateway>/browser` (no published port of its own); `bun run browser:test` builds the
  image and runs this service's tests inside a container built from it (`scripts/test-server.ps1`).
- `infrastructure/configuration/services/browser/local.env` (Git-ignored; example tracked): `BROWSER_PORT`,
  `BROWSER_UID`, `BROWSER_GID` (your host user,
  default 1000 for standalone operation). The full stack uses the shared non-root account in `infrastructure/configuration/bootstrap/local.env` so the app can read the unchanged mode-0600 service token.
- `data/api.token`: bearer token generated on first start (32 random bytes, base64url, file mode
  0600), same mechanism as Conductor's. Every route but `/health` needs
  `Authorization: Bearer <api.token>`.
- `bun run --cwd infrastructure/browser test` runs the policy tests anywhere, and the browser
  tests (a real Chromium, driving a local fixture site — never the real internet) wherever a
  Chromium is reachable; set `BROWSER_CHROMIUM_PATH` to point at a host-installed Chromium
  (optional; the container always uses the Playwright image's bundled browser instead). Without
  either, the browser tests are skipped, not failed.
- Never put real credentials or personal data in a test fixture; a page's text is passed to tests
  as untrusted data, not interpreted.

Operator rules are centralized in `infrastructure/configuration/services/browser/policy.json`: pool capacity and idle/wait pacing, HTTP/body/text bounds, page/extraction limits, navigation/action deadlines, locale/viewport, search order, DNS cache and blocked host/IP ranges. The service loads and validates this file before accepting requests; source modules implement the browser operations and protocol/address parsing.
