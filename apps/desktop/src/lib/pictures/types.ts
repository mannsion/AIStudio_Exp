import type { AgentAttachment } from '~/lib/agents/types'
import type { VisionRecord } from '~/lib/vision/types'

/**
 * Pictures across the app: every picture any plugin keeps (a Scratchpad image, a Bulk version, a Detail
 * version or reference, a hero step, a Video Scratch bin picture, a Model Studio render, an import) is
 * named by a `PictureRef` and has one `PictureMetadata`, which travels with it: drags carry it, a copy keeps it (vision and
 * judge included, never run again) and adds where it came from, and a run on it makes a new picture with new metadata.
 *
 * A plugin stores only the part it cannot derive from its own record, the `StoredPicture` block (`picture` in its record):
 * where the picture came from, its lineage, its vision and judge records. Everything else (size, label, how it was made)
 * its adapter derives from the record when asked (src/server/pictures).
 */

/**
 * A picture: the source that keeps it (one adapter each, src/server/pictures: `scratch-image`, `edit-version`,
 * `detail-version`, `detail-reference`, `import`, `scratch-media`, `forge-render`) and that
 * source's own handle for it (opaque to everyone else).
 */
export type PictureRef = { source: string; ref: string }
/** One string per picture (`source:ref`), for keys, events and query keys. */
export const pictureKey = (ref: PictureRef) => `${ref.source}:${ref.ref}`
export function parsePictureKey(key: string): PictureRef | null {
  const at = key.indexOf(':')
  return at > 0 && at < key.length - 1 ? { source: key.slice(0, at), ref: key.slice(at + 1) } : null
}

/** What brought the picture into being. */
export type PictureOrigin =
  /** a model run made it from words */
  | { by: 'generated' }
  /** a model run changed another picture (lineage names it) */
  | { by: 'edited' }
  /** no model: resized, cropped, split */
  | { by: 'derived' }
  /** cut from a video (lineage names the take or clip when there is one) */
  | { by: 'frame' }
  /** brought into AIStudio from outside, through Image › Import only */
  | {
    by: 'imported'
    /** the file's name and the folder it was in (relative to the folder dropped or chosen; '' for a single file) */
    filename: string; folder: string
    /** the file as it came: its format (png, jpeg, webp…), bytes, pixel size and SHA-256 */
    format: string; bytes: number; width: number; height: number; sha256: string
    importedAt: number
    /** read from the file when it says (EXIF): when it was taken, the camera */
    taken: string | null; camera: string | null
  }

/** One step back: the picture this one came from and how. Newest last; a copy appends one. */
export type PictureLineage = { ref: PictureRef; label: string; how: 'copied' | 'edited' | 'derived' | 'reference' | 'frame' | 'imported'; at: number }

/** How a model run made it, when one did (derived from the plugin's record). */
export type PictureMade = {
  operation: string
  workflow: string | null
  prompt: string | null
  negative: string | null
  model: string | null
  loras: { name: string; strength: number }[]
  seed: number | null
  steps: number | null
  /** other pictures the run read (references, a control picture) */
  references: PictureRef[]
  /** what the user asked the agent that made it, and the guidance in force (concept, rules, goal), when an agent made it */
  request?: string | null
  brief?: { concept: string; rules: string[]; goal: string | null } | null
}

/** What the picture judge (a model that sees pictures) says about a picture; `pending` while it looks. */
export type JudgeRecord =
  | { state: 'pending'; at: number }
  | {
    state: 'ready'; at: number
    /** the provider and model that judged */
    model: string
    /** one paragraph on what the picture shows */
    caption: string
    /** short lowercase tags (subjects, setting, style, colours) */
    tags: string[]
    /** the people and things that matter in it, a few words each */
    subjects: string[]
    /** medium and style in a few words ("photograph, natural light", "anime illustration") */
    style: string
    /** how good a picture it is (0–10) and what is wrong with it (artifacts, blur, extra fingers, cut-off subject…) */
    quality: { score: number; problems: string[] }
    /** text written in the picture, when there is any */
    text: string | null
    /** adult content */
    nsfw: boolean
  }
  | { state: 'failed'; at: number; error: string }
  /** no judge is set up (no model that sees pictures chosen) */
  | { state: 'unavailable'; at: number; reason: string }

/** The part of a picture's metadata a plugin keeps in its own record (as `picture`). Old records without it read as `defaultStoredPicture`. */
export type StoredPicture = {
  origin: PictureOrigin
  lineage: PictureLineage[]
  /** missing: vision never ran on it */
  vision?: VisionRecord
  /** missing: the judge never ran on it */
  judge?: JudgeRecord
}

/** Everything about a picture, as it travels. */
export type PictureMetadata = StoredPicture & {
  schema: 'aistudio.picture/1'
  ref: PictureRef
  label: string
  width: number
  height: number
  bytes: number
  contentType: 'image/png'
  createdAt: number
  made: PictureMade | null
}

/** A picture being dragged (`PICTURE_MIME`, ./drag.ts): what it is, a thumbnail to show, its metadata when the source has it at hand, and how an agent takes it as an attachment. */
export type DraggedPicture = {
  ref: PictureRef
  label: string
  /** a thumbnail URL the drop target may show (tab session included) */
  thumbnailUrl: string
  metadata?: PictureMetadata
  /** the plugin's own attachment for it, when it has one; else agents take it as `{ kind: 'picture', source, ref }` */
  attachment?: AgentAttachment
}
