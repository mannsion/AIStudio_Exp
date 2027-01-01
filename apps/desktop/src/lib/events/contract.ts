export type { AppTopic, ConductorTopic, EventPayloads, EventScope, EventTopic, HubEvent } from '../../../../../infrastructure/conductor/backplane/contract'
import type { EventScope, HubEvent } from '../../../../../infrastructure/conductor/backplane/contract'

/**
 * The browser side of the event hub. Scopes, topics and payloads are the backplane contract the app and
 * Conductor share (infrastructure/conductor/backplane/contract.ts); this adds the SSE channel to the tabs.
 *
 * - Transport is one Server-Sent Events connection per tab session (`GET /api/events`), not a WebSocket:
 *   `WebSocket upgrade` needs a request handed to it by `Bun.serve` itself, and under `bun run dev`
 *   requests reach the route through Vite's dev middleware (srvx's node-http compatible server), which
 *   reconstructs the `Request` rather than passing through the original upgrade — the upgrade fails there.
 *   SSE is a plain streamed HTTP response, so it works unchanged in dev (Vite) and release (Nitro's
 *   `bun`/srvx preset) alike. Commands stay separate TanStack Start server functions (HTTP).
 * - The browser lists every scope it wants on the query string (`scopes`, comma-separated) plus the last
 *   `seq` it applied per scope (`after`, a JSON object); changing the scope set means reconnecting with a
 *   new query string (SSE is receive-only, so there is no in-band subscribe/unsubscribe message).
 * - A session may subscribe only to `global`, its own `session:<id>` and the workspace it is attached to;
 *   global events never carry workspace details.
 */

/** Header (server functions) and query parameters (the SSE connection) that identify the browser tab session. */
export const SESSION_HEADER = 'x-aistudio-session'
export const SESSION_QUERY = 'session'
/** Comma-separated list of scopes to stream. */
export const SCOPES_QUERY = 'scopes'
/** JSON object of `{ [scope]: lastAppliedSeq }`, omitted or missing a scope to start that scope fresh. */
export const AFTER_QUERY = 'after'


/** One SSE frame's JSON `data:` payload. */
export type ServerMessage =
  | { type: 'event'; event: HubEvent }
  | { type: 'snapshot-required'; scope: EventScope; seq: number } // `after` was too old: refetch, then continue from `seq`
  | { type: 'denied'; scope: EventScope }
