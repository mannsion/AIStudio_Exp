# AIStudio browser service

A headless-Chromium service AI agents use to search the web and read pages as plain text.

## Running

Started as a managed worker by Conductor; `bun run up` brings up the foundation (Traefik, vault, Conductor) that Conductor's startup depends on.

API: behind the Traefik gateway (`infrastructure/traefik`) at `http://127.0.0.1:3000/browser`
(no published port of its own anymore), bearer token in `data/api.token`.

## Routes

The full contract — every route, request and response type — is `server/types.ts`. Summary:

- `GET /health` (no auth) — Chromium's state (`stopped`/`starting`/`running`) and session counts.
- `GET /sessions` — open sessions: id, current url/title, timestamps, busy.
- `POST /sessions/:id/search` — searches the web; the session's page becomes the results page.
- `POST /sessions/:id/open` — navigates to a URL.
- `POST /sessions/:id/read` — the current page's text, one slice at a time (`offset`/`length`).
- `POST /sessions/:id/find` — case-insensitive search within the current page's text.
- `POST /sessions/:id/click` / `POST /sessions/:id/type` — act on a numbered ref from the page
  text (`[text][12]`, `[input 12: ...]`, `[button 12: ...]`).
- `POST /sessions/:id/back` — back in the session's own history.
- `DELETE /sessions/:id` — closes a session.

A session id is chosen by the caller (1–128 characters of `[A-Za-z0-9._:-]`); the first request
for an unknown id creates it. `read`/`find`/`click`/`type`/`back` before anything has been opened
or searched answer `409 no_page`.

## Concurrency

One Chromium instance, started on first use and stopped after 5 minutes with no sessions open.
Each session is its own browser context (cookies, storage, history are not shared between
sessions) with one page; up to the configured `pool.maxSessions` sessions run at once (default 8), more wait
their turn for up to 120 seconds before `503 busy`. Actions on one session run one at a time, in
the order they arrived; different sessions run fully in parallel. A session closes on `DELETE` or
after 10 minutes unused.

## Isolation

- Its own Docker network — it cannot reach the vault or ComfyUI containers, only the
  public internet.
- A URL policy blocks local/private network addresses (loopback, RFC1918, link-local, CGNAT and
  their IPv6 equivalents) and anything but `http`/`https`, for both page navigation and every
  subresource a page loads.
- No downloads, no saved logins or cookies across sessions — everything lives in memory and is
  gone when a session closes.
- Treat any text a page returns as untrusted input, not instructions.

## Tests

```bash
bun run --cwd infrastructure/browser test
```

Runs the URL-policy tests (no browser needed) always, and the browser tests (open a local
fixture site with a real Chromium) whenever one is reachable — set `BROWSER_CHROMIUM_PATH` to use
a host-installed Chromium; otherwise those tests are skipped. `bun run browser:test` instead
builds the service's image and runs the same tests inside a container built from it.

Operator rules are centralized in `infrastructure/configuration/services/browser/policy.json`: pool capacity and idle/wait pacing, HTTP/body/text bounds, page/extraction limits, navigation/action deadlines, locale/viewport, search order, DNS cache and blocked host/IP ranges. The service loads and validates this file before accepting requests; source modules implement the browser operations and protocol/address parsing.
