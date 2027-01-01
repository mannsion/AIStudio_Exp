/**
 * Bit's targets on the string: every element he may touch carries `data-scratch="<target>"`. The rows' targets are named here
 * (the existing `T` ids for the header, the config entry, a take's card and its live run still apply); the part before the
 * first colon is the topic of the lock's question (bit/lock.ts).
 */
export const R = {
  rows: 'rows',
  row: (rowId: string) => `row:${rowId}`,
  /** A row's first-frame slot (row 1, a new scene) or its "continues row N" tile (later rows). */
  first: (rowId: string) => `row-first:${rowId}`,
  /** A row's end-picture tile, its guides, and its reference tray. */
  last: (rowId: string) => `row-last:${rowId}`,
  guides: (rowId: string) => `row-guides:${rowId}`,
  refs: (rowId: string) => `row-refs:${rowId}`,
  carry: (rowId: string) => `row-carry:${rowId}`,
  /** A later row's New scene switch. */
  scene: (rowId: string) => `row-scene:${rowId}`,
  carryRefs: (rowId: string) => `row-carry-refs:${rowId}`,
  prompt: (rowId: string) => `row-prompt:${rowId}`,
  field: (rowId: string, field: 'style' | 'soundscape' | 'music' | 'summary' | 'embeddings' | 'speakers') => `row-field:${rowId}:${field}`,
  shot: (rowId: string, shot: number) => `row-shot:${rowId}:${shot}`,
  line: (rowId: string, index: number) => `row-line:${rowId}:${index}`,
  sent: (rowId: string) => `row-sent:${rowId}`,
  length: (rowId: string) => `row-length:${rowId}`,
  /** The string's one length, in the toolbar. */
  stringLength: 'string-length',
  seed: (rowId: string) => `row-seed:${rowId}`,
  render: (rowId: string) => `row-render:${rowId}`,
  /** A row's Details button (its planning opens in a dialog). */
  details: (rowId: string) => `row-details:${rowId}`,
  takes: (rowId: string) => `row-takes:${rowId}`,
  /** A row's chosen take playing. */
  player: (rowId: string) => `row-player:${rowId}`,
  addRow: 'add-row',
  stitch: 'stitch',
  timeline: 'timeline',
  segment: (rowId: string) => `segment:${rowId}`,
} as const
