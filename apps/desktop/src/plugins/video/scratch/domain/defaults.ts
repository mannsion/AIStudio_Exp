import { H3_FAST_EDGE, H3_FPS, H3_SECONDS, h3Canvas, h3Frames } from '~/lib/video/h3'
import type { H3Speaker, H3Words } from '~/lib/video/types'
import type { ScratchDraft, ScratchLook, ScratchMusic, ScratchParts, ScratchRow, ScratchRowMedia, ScratchScript, ScratchSession, ScratchVideo } from '../contracts/types'
import { newRow } from './rows'

/** Video › Scratch's starting values: a new session, an empty draft, the picture and edit looks. */

export const DEFAULT_PICTURES: ScratchLook = { engine: 'krea2', model: null, loras: [], steps: null }
export const DEFAULT_EDITS: ScratchLook = { engine: 'qwen-image', model: null, loras: [], steps: null }
/** Songs run on the music engine's own checkpoint and sampling until the session says otherwise. */
export const DEFAULT_MUSIC: ScratchMusic = { model: null, steps: null, cfg: null }

/** The H3 settings of a new session: the engine's first mode, 16:9 on the Fast canvas (1216×704), five seconds, a new seed every take, one take per Render. */
export function defaultVideo(mode: string): ScratchVideo {
  return {
    mode, steps: null, sampler: null, scheduler: null, shift: null, attention: null, sparse: null, refDetail: 'match', loras: [],
    aspect: '16:9', edge: 'fast', size: h3Canvas('16:9', null, H3_FAST_EDGE), seconds: H3_SECONDS.default, seed: null, variations: 1, checkpoints: { frames: null, references: null },
  }
}

/** The parts of a draft with nothing in them. */
export function emptyParts(): ScratchParts {
  return { first: null, last: null, guides: [], continueFrom: null, audioAt: null, pictures: [], videos: [], audios: [], control: null }
}

/** A row with nothing in it besides its words. */
export function emptyRowMedia(): ScratchRowMedia {
  return { last: null, guides: [], audioAt: null, pictures: [], videos: [], audios: [], control: null }
}

/** Words with every field empty and one empty shot. */
export function emptyWords(shotId: string = crypto.randomUUID()): H3Words {
  return { style: '', shots: [{ id: shotId, at: 0, text: '' }], speakers: [], lines: [], soundscape: '', music: '', summary: '', embeddings: [], raw: null }
}

export function emptyDraft(): ScratchDraft {
  return { parts: emptyParts(), words: emptyWords() }
}

/** How long an H3Test shot runs at first: room for an action and a line (on H3's frame grid). */
const H3TEST_SECONDS = Math.round(h3Frames(8) / H3_FPS * 100) / 100

/** A new session; `mode` is the id of the H3 engine's first mode. */
export function newSession(input: { id: string; name: string; mode: string; now: number; kind?: 'string' | 'test' }): ScratchSession {
  const seconds = input.kind === 'test' ? H3TEST_SECONDS : H3_SECONDS.default
  return {
    ...input.kind === 'test' ? { kind: 'test' as const } : {},
    id: input.id, name: input.name, createdAt: input.now, updatedAt: input.now, revision: 1, loraStrengthsFollowPages: true, lookLorasFollowPages: true,
    video: { ...defaultVideo(input.mode), seconds }, pictures: structuredClone(DEFAULT_PICTURES), edits: structuredClone(DEFAULT_EDITS), music: { ...DEFAULT_MUSIC }, draft: emptyDraft(), rows: [newRow(crypto.randomUUID(), seconds)],
    cast: [], selectedTakeId: null, overrides: {}, rules: [], script: null,
  }
}

/**
 * A session read from disk in today's shape: fields an older document lacks get their starting values, so a session saved
 * before a field existed still opens. A document that is not an object with this id is not a session.
 */
export function upgradeSession(stored: Partial<ScratchSession> & { id: string; rowsFrom?: unknown }, mode: string): ScratchSession {
  // the string-wide Frames/References switch is gone: every row sends all its inputs (rows read without `carryRefs` carry, `newRow`)
  const { rowsFrom: _rowsFrom, ...raw } = stored
  const base = newSession({ id: raw.id, name: raw.name ?? 'Scratch', mode, now: raw.createdAt ?? Date.now() })
  const draft = raw.draft ?? base.draft
  // a session saved before the canvas choice keeps the full canvas it has
  const read = { ...base.video, ...raw.video, edge: raw.video?.edge ?? 'full', checkpoints: { ...base.video.checkpoints, ...raw.video?.checkpoints } }
  // each row keeps its own length; the session's is what new rows start with
  const video = read
  const rows = upgradeRows(raw, draft, video.seconds)
  // one-time: a stored H3 LoRA strength of exactly 1 was the old hard default, so it now follows the LoRA's page (null)
  const lorasUpgraded = raw.loraStrengthsFollowPages === true
  // and once for the picture and edit LoRAs
  const looksUpgraded = raw.lookLorasFollowPages === true
  const follow = (look: ScratchLook): ScratchLook => looksUpgraded ? look : { ...look, loras: (look.loras ?? []).map((lora) => lora.strength === 1 ? { ...lora, strength: null } : lora) }
  return {
    ...base, ...raw,
    loraStrengthsFollowPages: true, lookLorasFollowPages: true,
    video: lorasUpgraded ? video : { ...video, loras: (video.loras ?? []).map((lora) => lora.strength === 1 ? { ...lora, strength: null } : lora) },
    rows,
    cast: raw.cast ?? castOf(rows),
    music: { ...base.music, ...raw.music },
    pictures: follow({ ...base.pictures, ...raw.pictures }), edits: follow({ ...base.edits, ...raw.edits }),
    draft: { parts: { ...base.draft.parts, ...draft.parts }, words: { ...base.draft.words, ...draft.words, shots: draft.words?.shots?.length ? draft.words.shots : base.draft.words.shots } },
    overrides: raw.overrides ?? {}, rules: raw.rules ?? [], selectedTakeId: raw.selectedTakeId ?? null, ...raw.activeRowId ? { activeRowId: raw.activeRowId } : {}, script: raw.script ? upgradeScript(raw.script) : null,
    revision: typeof raw.revision === 'number' ? raw.revision : 1, updatedAt: raw.updatedAt ?? base.updatedAt,
  }
}

/** A stored script as it reads now: one from before plans has every row written and no size asked. */
function upgradeScript(script: ScratchScript): ScratchScript {
  return { ...script, asked: script.asked ?? null, rows: script.rows.map((row) => ({ ...row, written: row.written ?? true })) }
}

/** The voices of a session from before the cast: each speaker id once, with the first voice its rows gave it. */
function castOf(rows: readonly ScratchRow[]): H3Speaker[] {
  const found = new Map<string, H3Speaker>()
  for (const row of rows) {
    for (const speaker of row.words.speakers) if (!found.has(speaker.id) && speaker.voice.trim()) found.set(speaker.id, { id: speaker.id, name: speaker.name ?? '', voice: speaker.voice })
  }
  return [...found.values()]
}

/**
 * The string of a session read from disk: its rows with every field filled in; a session from before the string has one row,
 * made from its draft (the session's id is that row's id, so it stays the same on every read until the session is saved).
 */
function upgradeRows(raw: Partial<ScratchSession> & { id: string }, draft: ScratchDraft, seconds: number): ScratchRow[] {
  const rows: Partial<ScratchRow>[] = raw.rows?.length ? raw.rows : [{ id: raw.id, words: draft.words, first: draft.parts?.first ?? null }]
  return rows.map((row) => {
    const base = newRow(row.id ?? crypto.randomUUID(), seconds)
    return { ...base, ...row, seconds: typeof row.seconds === 'number' && Number.isFinite(row.seconds) ? row.seconds : seconds, media: { ...emptyRowMedia(), ...row.media }, words: { ...base.words, ...row.words, shots: row.words?.shots?.length ? row.words.shots : base.words.shots } }
  })
}
