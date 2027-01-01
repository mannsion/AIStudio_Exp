/**
 * Which build of the app this code belongs to: one id per release build or dev-server start, baked into both the
 * browser and the server code (vite.config.ts `define`). A tab running other code than the server (a page restored
 * from the browser's history cache, a tab left open across an upgrade or dev restart) learns it on its next server
 * call and reloads, instead of calling functions this server does not have.
 */
declare const __AISTUDIO_BUILD__: string

export const BUILD_ID: string = typeof __AISTUDIO_BUILD__ === 'string' ? __AISTUDIO_BUILD__ : 'unbuilt'
/** Sent with every server function call: the caller's build. */
export const BUILD_HEADER = 'x-aistudio-build'
/** On the refusal of a call from another build: the server's build. */
export const STALE_HEADER = 'x-aistudio-stale'
