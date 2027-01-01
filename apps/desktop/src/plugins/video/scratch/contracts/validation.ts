import * as v from 'valibot'
import type { AppPolicies } from '~/lib/policies/schema'
import { createRefineChoiceSchema } from '~/lib/image-inference/refine'
import { createFaceChoiceSchema } from '~/lib/image-inference/face'
import { createAgentSessionOverridesSchema } from '~/lib/agents/override-validation'
import { H3_RECIPE_IDS, type ScratchChange } from './types'

/** Input schemas of Scratch's server functions and Bit's tools; text bounds and counts come from the policies. */
export const scratchIdSchema = v.pipe(v.string(), v.uuid())

const poseJson = v.looseObject({
  canvas_width: v.pipe(v.number(), v.minValue(1)), canvas_height: v.pipe(v.number(), v.minValue(1)),
  people: v.pipe(v.array(v.looseObject({ pose_keypoints_2d: v.array(v.number()) })), v.maxLength(8)),
})

export function createVideoValidation(policies: AppPolicies) {
  const limits = policies.validation
  const scratch = policies.video.scratch
  const name = v.pipe(v.string(), v.trim(), v.minLength(1), v.maxLength(limits.nameChars))
  const line = v.pipe(v.string(), v.trim(), v.maxLength(limits.labelChars))
  const long = v.pipe(v.string(), v.trim(), v.maxLength(limits.longTextChars))
  const identifier = v.pipe(v.string(), v.trim(), v.minLength(1), v.maxLength(limits.identifierChars))
  const path = v.pipe(v.string(), v.trim(), v.minLength(1), v.maxLength(limits.pathChars))
  const seed = v.nullable(v.pipe(v.number(), v.integer(), v.minValue(0), v.maxValue(Number.MAX_SAFE_INTEGER)))
  const fraction = v.pipe(v.number(), v.minValue(0), v.maxValue(1))
  const strength = v.pipe(v.number(), v.minValue(-2), v.maxValue(2))
  /** A bin item (its id) or a take's clip (`take:<id>`). */
  const mediaKey = v.pipe(v.string(), v.trim(), v.minLength(1), v.maxLength(80))
  /** A LoRA stack (H3's, the pictures', the edits'): a strength of null follows the LoRA's page. */
  const loras = v.pipe(v.array(v.strictObject({ name: path, strength: v.nullable(strength) })), v.maxLength(8))
  /** A checkpoint's loader name (H3 or Music 3): trimmed text up to 300 characters, or null for the engine's own. */
  const loader = v.nullable(v.pipe(v.string(), v.trim(), v.maxLength(300)))

  const sparse = v.strictObject({ method: v.picklist(['vsa', 'sol-attn', 'sla']), value: v.pipe(v.number(), v.minValue(0), v.maxValue(100)), start: fraction, end: fraction })
  const video = v.partial(v.strictObject({
    mode: identifier,
    steps: v.nullable(v.pipe(v.number(), v.integer(), v.minValue(1), v.maxValue(100))),
    sampler: v.nullable(identifier), scheduler: v.nullable(identifier),
    shift: v.nullable(v.strictObject({ video: v.pipe(v.number(), v.minValue(0), v.maxValue(30)), audio: v.pipe(v.number(), v.minValue(0), v.maxValue(30)) })),
    attention: v.nullable(v.picklist(['kitchen', 'pytorch'])),
    sparse: v.nullable(v.union([v.literal(false), sparse])),
    refDetail: v.picklist(['match', 'max']),
    sound: v.strictObject({ pass: v.picklist(['auto', 'on', 'off']), steps: v.pipe(v.number(), v.integer(), v.minValue(1), v.maxValue(50)), denoise: v.pipe(v.number(), v.minValue(0.05), v.maxValue(1)) }),
    loras,
    aspect: v.picklist(['auto', '16:9', '9:16', '1:1', '4:3', '3:4', '21:9', '2:3', '3:2', 'custom']),
    size: v.strictObject({ width: v.pipe(v.number(), v.minValue(32), v.maxValue(4096)), height: v.pipe(v.number(), v.minValue(32), v.maxValue(4096)) }),
    edge: v.picklist(['fast', 'full']),
    seconds: v.pipe(v.number(), v.minValue(4), v.maxValue(15)),
    seed,
    variations: v.pipe(v.number(), v.integer(), v.minValue(1), v.maxValue(scratch.variationsMax)),
    checkpoints: v.partial(v.strictObject({ frames: loader, references: loader })),
  }))
  const music = v.partial(v.strictObject({
    model: loader,
    steps: v.nullable(v.pipe(v.number(), v.integer(), v.minValue(1), v.maxValue(100))),
    cfg: v.nullable(v.pipe(v.number(), v.minValue(0), v.maxValue(20))),
  }))
  const look = v.partial(v.strictObject({ engine: identifier, model: v.nullable(path), loras, steps: v.nullable(v.pipe(v.number(), v.integer(), v.minValue(1), v.maxValue(150))), refine: v.nullable(createRefineChoiceSchema(policies)), face: v.nullable(createFaceChoiceSchema(policies)),
    sampler: v.nullable(v.pipe(v.string(), v.trim(), v.maxLength(64))), scheduler: v.nullable(v.pipe(v.string(), v.trim(), v.maxLength(64))),
    cfg: v.nullable(v.pipe(v.number(), v.finite(), v.minValue(0), v.maxValue(30))), negative: v.nullable(v.pipe(v.string(), v.maxLength(4000))),
    scale: v.nullable(v.picklist([1, 1.5, 2])) }))

  const retention = v.picklist(['fully_preserved', 'partially_preserved', 'attribute_transfer', 'weak_reference'])
  const audioRetention = v.picklist(['fully_copy', 'partially_copy', 'reference', 'weak_reference'])
  const seconds = v.pipe(v.number(), v.minValue(0), v.maxValue(600))
  const rig = v.strictObject({
    width: v.pipe(v.number(), v.minValue(1)), height: v.pipe(v.number(), v.minValue(1)),
    keys: v.pipe(v.array(v.strictObject({ at: seconds, pose: poseJson })), v.maxLength(240)),
  })
  const timing = { strength: v.pipe(v.number(), v.minValue(0), v.maxValue(2)), start: fraction, end: fraction }
  const control = v.nullable(v.union([
    v.strictObject({
      type: v.picklist(['pose', 'depth', 'canny', 'hed', 'mlsd', 'scribble', 'layout', 'gray']),
      source: v.variant('kind', [v.strictObject({ kind: v.literal('video'), key: mediaKey, preprocess: v.boolean() }), v.strictObject({ kind: v.literal('rig'), rig })]),
      ...timing,
    }),
    v.strictObject({ type: v.literal('inpaint'), source: v.strictObject({ kind: v.literal('video'), key: mediaKey }), mask: mediaKey, ...timing }),
  ]))
  const parts = v.partial(v.strictObject({
    first: v.nullable(mediaKey), last: v.nullable(mediaKey),
    guides: v.pipe(v.array(v.strictObject({ key: mediaKey, at: seconds })), v.maxLength(8)),
    continueFrom: v.nullable(v.strictObject({ key: mediaKey, audio: v.boolean() })),
    audioAt: v.nullable(v.strictObject({ key: mediaKey, at: seconds })),
    pictures: v.pipe(v.array(v.strictObject({ key: mediaKey, name: line, notes: long, retention })), v.maxLength(9)),
    videos: v.pipe(v.array(v.strictObject({ key: mediaKey, use: v.picklist(['edit', 'continue', 'structure', 'reference']), audio: v.boolean(), notes: long, retention })), v.maxLength(3)),
    audios: v.pipe(v.array(v.strictObject({ key: mediaKey, use: v.picklist(['voice', 'music', 'copy']), speaker: v.nullable(line), notes: long, retention: audioRetention })), v.maxLength(3)),
    control,
  }))
  /** A voice: its id (`S1`), the name the shots call the speaker by, how it sounds. */
  const speaker = v.strictObject({ id: line, voice: long, name: v.optional(line), age: v.optional(v.nullable(v.pipe(v.number(), v.integer(), v.minValue(0), v.maxValue(150)))) })
  const words = v.partial(v.strictObject({
    style: long,
    shots: v.pipe(v.array(v.strictObject({ id: v.pipe(v.string(), v.maxLength(80)), at: seconds, text: long })), v.maxLength(12)),
    speakers: v.pipe(v.array(speaker), v.maxLength(8)),
    lines: v.pipe(v.array(v.strictObject({ id: v.pipe(v.string(), v.maxLength(80)), speaker: line, language: line, words: long, shot: v.pipe(v.number(), v.integer(), v.minValue(1), v.maxValue(12)), voiceover: v.boolean(), action: v.optional(long), after: v.optional(v.pipe(v.number(), v.integer(), v.minValue(0), v.maxValue(60))) })), v.maxLength(60)),
    soundscape: long, music: long, summary: long,
    embeddings: v.pipe(v.array(identifier), v.maxLength(8)),
    raw: v.nullable(v.pipe(v.string(), v.maxLength(limits.longTextChars * 4))),
  }))

  /** The Writer's script (types.ts `ScratchScript`), as `plan_script` and `write_rows` keep it; a stored row without `written` was written whole. */
  const scriptEvent = v.variant('kind', [
    v.strictObject({ kind: v.literal('action'), text: long }),
    v.strictObject({ kind: v.literal('line'), speaker: line, action: long, words: long, language: line, voiceover: v.boolean() }),
    v.strictObject({ kind: v.literal('cut'), at: seconds, text: long }),
  ])
  const script = v.nullable(v.strictObject({
    version: v.pipe(v.number(), v.integer(), v.minValue(1)), at: v.number(), request: long, logline: long, style: long,
    asked: v.optional(v.nullable(v.strictObject({ least: v.pipe(v.number(), v.integer(), v.minValue(1)), most: v.pipe(v.number(), v.integer(), v.minValue(1)), why: long, seconds: v.optional(v.nullable(v.pipe(v.number(), v.minValue(0), v.maxValue(86_400)))) })), null),
    cast: v.pipe(v.array(v.strictObject({ id: line, name: line, look: long, voice: long, age: v.optional(v.nullable(v.pipe(v.number(), v.integer(), v.minValue(0), v.maxValue(150)))), wears: v.optional(v.pipe(v.array(line), v.maxLength(24))) })), v.maxLength(8)),
    rows: v.pipe(v.array(v.strictObject({
      keep: v.boolean(), written: v.optional(v.boolean(), true), beat: long, cause: long, opens: long, ends: long, inFrame: v.pipe(v.array(line), v.maxLength(12)),
      events: v.pipe(v.array(scriptEvent), v.maxLength(40)), soundscape: long, music: long,
      seconds: v.optional(v.nullable(v.pipe(v.number(), v.minValue(4), v.maxValue(15)))), newScene: v.optional(v.boolean()),
      wardrobe: v.optional(v.pipe(v.array(v.strictObject({ who: line, off: v.pipe(v.array(line), v.maxLength(12)), on: v.pipe(v.array(line), v.maxLength(12)), where: v.optional(long) })), v.maxLength(12))),
    })), v.maxLength(scratch.script.rowsMax)),
    problems: v.pipe(v.array(long), v.maxLength(60)),
    appliedAt: v.nullable(v.number()),
  }))

  const change = v.variant('kind', [
    v.strictObject({ kind: v.literal('name'), name }),
    v.strictObject({ kind: v.literal('parts'), parts }),
    v.strictObject({ kind: v.literal('words'), words }),
    v.strictObject({ kind: v.literal('video'), video }),
    v.strictObject({ kind: v.literal('pictures'), look }),
    v.strictObject({ kind: v.literal('opening'), opening: v.picklist(['picture', 'words']) }),
    v.strictObject({ kind: v.literal('edits'), look }),
    v.strictObject({ kind: v.literal('music'), music }),
    v.strictObject({
      kind: v.literal('overrides'),
      overrides: createAgentSessionOverridesSchema(limits.longTextChars * 8),
    }),
    v.strictObject({ kind: v.literal('rules'), rules: v.pipe(v.array(v.strictObject({ id: v.pipe(v.string(), v.maxLength(80)), text: long })), v.maxLength(40)) }),
    v.strictObject({ kind: v.literal('select'), takeId: v.nullable(scratchIdSchema) }),
    v.strictObject({ kind: v.literal('active'), rowId: scratchIdSchema }),
    v.strictObject({ kind: v.literal('addRow'), after: v.optional(v.nullable(scratchIdSchema)), words: v.optional(words) }),
    v.strictObject({ kind: v.literal('length'), seconds: v.pipe(v.number(), v.minValue(4), v.maxValue(15)) }),
    v.strictObject({ kind: v.literal('cast'), cast: v.pipe(v.array(speaker), v.maxLength(8)) }),
    v.strictObject({ kind: v.literal('script'), script }),
    v.strictObject({
      kind: v.literal('row'), rowId: scratchIdSchema,
      row: v.partial(v.strictObject({
        words, first: v.nullable(mediaKey), fresh: v.boolean(), carryAudio: v.boolean(), carryRefs: v.boolean(), seconds: v.pipe(v.number(), v.minValue(4), v.maxValue(15)), seed, chosenTakeId: v.nullable(scratchIdSchema), beat: long, ends: long, linked: v.boolean(), ownPictures: v.boolean(),
        media: v.partial(v.strictObject({ last: parts.entries.last, guides: parts.entries.guides, audioAt: parts.entries.audioAt, pictures: parts.entries.pictures, videos: parts.entries.videos, audios: parts.entries.audios, control: parts.entries.control })),
      })),
    }),
    v.strictObject({ kind: v.literal('autoAsked'), at: v.pipe(v.number(), v.integer(), v.minValue(0)) }),
    v.strictObject({
      kind: v.literal('redo'), rowId: v.nullable(scratchIdSchema), feedback: v.optional(long), at: v.pipe(v.number(), v.integer(), v.minValue(0)),
    }),
    v.strictObject({
      kind: v.literal('recipe'), recipe: v.picklist(H3_RECIPE_IDS),
      choice: v.nullable(v.strictObject({ checkpoints: v.optional(v.strictObject({ frames: loader, references: loader })), loras: v.optional(loras) })),
    }),
    v.strictObject({ kind: v.literal('removeRow'), rowId: scratchIdSchema }),
    v.strictObject({ kind: v.literal('moveRow'), rowId: scratchIdSchema, to: v.pipe(v.number(), v.integer(), v.minValue(0), v.maxValue(100_000)) }),
  ]) as unknown as v.GenericSchema<ScratchChange>

  return {
    name, line, longText: long, identifier, change, seed,
    create: v.strictObject({ name: v.optional(name), from: v.optional(scratchIdSchema), kind: v.optional(v.picklist(['string', 'test'])) }),
    makePicture: v.strictObject({
      prompt: v.pipe(long, v.minLength(1)), count: v.optional(v.pipe(v.number(), v.integer(), v.minValue(1), v.maxValue(scratch.picturesMax))),
      aspect: v.optional(v.pipe(v.string(), v.regex(/^\d{1,4}:\d{1,4}$/, 'An aspect is two whole numbers like 16:9.'))),
      width: v.optional(v.pipe(v.number(), v.integer(), v.minValue(64), v.maxValue(4096))), height: v.optional(v.pipe(v.number(), v.integer(), v.minValue(64), v.maxValue(4096))),
      pose: v.optional(v.nullable(poseJson)), seed: v.optional(seed), label: v.optional(line),
    }),
    editPicture: v.strictObject({
      source: scratchIdSchema, instruction: v.pipe(long, v.minLength(1)), references: v.optional(v.pipe(v.array(scratchIdSchema), v.maxLength(3))), seed: v.optional(seed),
    }),
    makeMusic: v.strictObject({
      caption: v.pipe(long, v.minLength(1)), lyrics: long, seconds: v.pipe(v.number(), v.minValue(1), v.maxValue(600)), seed: v.optional(seed), label: v.optional(line),
    }),
    checkpointName: v.pipe(v.string(), v.trim(), v.minLength(1), v.maxLength(300)),
    extractFrame: v.strictObject({ take: scratchIdSchema, at: v.union([v.literal('last'), v.pipe(v.number(), v.minValue(0), v.maxValue(30))]) }),
    cutClip: v.strictObject({ take: scratchIdSchema, from: v.pipe(v.number(), v.minValue(0), v.maxValue(30)), to: v.pipe(v.number(), v.minValue(0), v.maxValue(30)) }),
    render: v.strictObject({ variations: v.optional(v.pipe(v.number(), v.integer(), v.minValue(1), v.maxValue(scratch.variationsMax))), seed: v.optional(seed), recipe: v.optional(v.picklist(H3_RECIPE_IDS)) }),
    label: name,
  }
}
export type VideoValidation = ReturnType<typeof createVideoValidation>
