import { H3_CONTINUE_FRAMES } from '~/lib/video/h3'
import { H3_FPS, onGrid, tailOnGrid } from './grid'
import type { H3AudioRetention, H3Control, H3ReferenceAudio, H3ReferenceVideo, H3Retention, H3Spec, H3Template, H3Words } from './types'

/**
 * The built-in templates: a partial shot with named holes the user fills from the pool, then edits freely.
 * A template is only a starting point: nothing here is a rule, and `fillTemplate` puts each pool item where its hole's role says.
 */

/** A take used as a reference video goes in as its tail, 56 frames at half size (about 4k tokens instead of 37k). */
export const DEFAULT_TAIL = { frames: 56, scale: 0.5 } as const

/** What a template starts from: the session's length, canvas and words (kept), and optionally its tail and continuation defaults. */
export type H3TemplateBase = { frames: number; width: number; height: number; words: H3Words; tail?: { frames: number; scale: number }; continueFrames?: number }

/** A speaker S1 for the templates that speak with a voice: the voice itself is written in the words. */
const SPEAKER_WORDS: H3Words = { style: '', shots: [], speakers: [{ id: 'S1', voice: '' }], lines: [], soundscape: '', music: '', summary: '', embeddings: [], raw: null }

const FIRST_HOLE = { id: 'first', role: 'first', label: 'First frame' } as const
const LAST_HOLE = { id: 'last', role: 'last', label: 'Last frame' } as const

export const H3_TEMPLATES: readonly H3Template[] = [
  {
    id: 'words-only', label: 'Words only', task: 'frames', holes: [], spec: {},
    description: 'No pictures: H3 makes the picture and the sound from the words alone.',
  },
  {
    id: 'first-frame', label: 'First frame', task: 'frames', holes: [{ ...FIRST_HOLE }], spec: {},
    description: 'The shot opens on this exact picture, stretched to the canvas.',
  },
  {
    id: 'last-frame', label: 'Last frame', task: 'frames', holes: [{ ...LAST_HOLE }], spec: {},
    description: 'The shot ends on this exact picture, cover-cropped to the canvas.',
  },
  {
    id: 'first-last', label: 'First and last frame', task: 'frames', holes: [{ ...FIRST_HOLE }, { ...LAST_HOLE }], spec: {},
    description: 'The shot opens on one picture and ends on another; H3 finds the way between them.',
  },
  {
    id: 'loop', label: 'Seamless loop', task: 'frames', holes: [{ id: 'picture', role: 'first', label: 'Loop picture' }], spec: {},
    description: 'One picture opens and closes the shot, so the end joins the start.',
  },
  {
    id: 'keyframes', label: 'Keyframes', task: 'frames',
    holes: [
      { id: 'start', role: 'pin', label: 'Opening picture', frame: 0 },
      { id: 'middle', role: 'pin', label: 'Middle picture', frame: 'mid' },
      { id: 'end', role: 'pin', label: 'Closing picture', frame: 'end' },
    ],
    spec: {},
    description: 'Pictures pinned along the shot (start, middle, end); H3 completes the motion between them. Drag more onto the picture lane for more.',
  },
  {
    id: 'references', label: 'References', task: 'references',
    holes: [{ id: 'subject-1', role: 'picture', label: 'Subject 1' }, { id: 'subject-2', role: 'picture', label: 'Subject 2' }, { id: 'subject-3', role: 'picture', label: 'Subject 3' }],
    spec: {},
    description: 'Pictures of the subjects, places and objects; the words point at them by name.',
  },
  {
    id: 'references-first-last', label: 'References with first and last frame', task: 'references',
    holes: [{ ...FIRST_HOLE }, { ...LAST_HOLE }, { id: 'subject-1', role: 'picture', label: 'Subject 1' }, { id: 'subject-2', role: 'picture', label: 'Subject 2' }],
    spec: {},
    description: 'Reference pictures, and a first and a last frame that go in as guides at frame 0 and at the end.',
  },
  {
    id: 'references-mid', label: 'References at the start and the middle', task: 'references',
    holes: [
      { id: 'subject-1', role: 'picture', label: 'Subject 1' },
      { id: 'subject-2', role: 'picture', label: 'Subject 2' },
      { id: 'start', role: 'pin', label: 'Picture at the start', frame: 0 },
      { id: 'middle', role: 'pin', label: 'Picture in the middle', frame: 'mid' },
    ],
    spec: {},
    description: 'Reference pictures, with a picture pinned at the first frame and another in the middle of the shot.',
  },
  {
    id: 'video-edit', label: 'Video edit', task: 'references',
    holes: [{ id: 'source', role: 'video', label: 'Video to edit', use: 'edit' }, { id: 'look', role: 'picture', label: 'Picture of the new look' }],
    spec: {},
    description: 'Restyle, replace or change a source video: the new shot is an edited version of it, with its sound.',
  },
  {
    id: 'motion-transfer', label: 'Motion transfer', task: 'references',
    holes: [{ id: 'motion', role: 'video', label: 'Video with the motion', use: 'structure' }, { id: 'performer', role: 'picture', label: 'Subject that performs it' }],
    spec: {},
    description: 'The subject performs the motion and structure of a video.',
  },
  {
    id: 'voice-dialogue', label: 'Voice-cloned dialogue', task: 'references',
    holes: [{ id: 'voice', role: 'audio', label: 'Voice sample', use: 'voice' }, { id: 'speaker', role: 'picture', label: 'Speaker' }],
    spec: { words: SPEAKER_WORDS },
    description: 'A speaker talks in the voice of a clip; write the lines for speaker S1 in the words.',
  },
  {
    id: 'lip-sync', label: 'Lip-sync to an audio line', task: 'frames',
    holes: [{ id: 'speaker', role: 'first', label: 'Speaker picture' }, { id: 'line', role: 'audio', label: 'Audio line', frame: 0 }],
    spec: { words: SPEAKER_WORDS },
    description: 'A recorded line is pinned at frame 0 on the first frame\'s speaker, and H3 lip-syncs to it.',
  },
  {
    id: 'music-video', label: 'Music video', task: 'frames',
    holes: [{ id: 'song', role: 'audio', label: 'Song', frame: 0 }, { ...FIRST_HOLE }],
    spec: {},
    description: 'A song pinned at frame 0 that the picture and the cuts follow.',
  },
  {
    id: 'pose-rig', label: 'Pose-rig performance', task: 'frames',
    holes: [{ id: 'performer', role: 'first', label: 'Performer picture' }],
    spec: { control: { type: 'pose', source: { kind: 'rig', rig: { width: 0, height: 0, keys: [] } }, strength: 1, start: 0, end: 1 } },
    description: 'A skeleton you pose at keyframes drives the motion; frames between are interpolated. Add poses in the control lane.',
  },
  {
    id: 'inpaint', label: 'Inpaint a region', task: 'frames',
    holes: [{ id: 'source', role: 'source', label: 'Video to change' }, { id: 'mask', role: 'mask', label: 'Mask (white is redrawn)' }],
    spec: { control: { type: 'inpaint', source: { kind: 'video', key: '' }, mask: '', strength: 1, start: 0, end: 1 } },
    description: 'Regenerates the white of a mask over a video and keeps the rest.',
  },
  {
    id: 'continue', label: 'Continue a take', task: 'frames', holes: [{ id: 'take', role: 'continue', label: 'Take to continue' }], spec: {},
    description: 'The last frames of a take, with their sound, open this shot, so motion, voices and room carry on.',
  },
  {
    id: 'extend-chain', label: 'Extend a chain', task: 'references', holes: [{ id: 'take', role: 'continue', label: 'Take to extend' }], spec: {},
    description: 'Continues a take on the reference model: its last frames are pinned at frame 0 and its tail goes in as a reference video, which carries on with no jump.',
  },
  {
    id: 'bridge', label: 'Bridge transition', task: 'frames',
    holes: [
      { id: 'from', role: 'first', label: 'Last frame of the outgoing clip' },
      { id: 'to', role: 'last', label: 'First frame of the incoming clip' },
      { id: 'outgoing', role: 'continue', label: 'Outgoing clip (optional: motion and sound carry over)' },
      { id: 'opening', role: 'audio', label: 'Opening sound of the incoming clip (optional)', frame: 'end' },
    ],
    spec: { frames: 124 },
    description: 'A short generated shot between two clips: it starts on the outgoing clip\'s last frame and ends on the incoming clip\'s first. Write what happens in between.',
  },
]

const VIDEO_USES: readonly string[] = ['edit', 'continue', 'structure', 'reference']
const AUDIO_USES: readonly string[] = ['voice', 'music', 'copy']

/** How much of a reference video the shot keeps, by what it is for. */
const VIDEO_RETENTION: Record<H3ReferenceVideo['use'], H3Retention> = { edit: 'partially_preserved', continue: 'fully_preserved', structure: 'partially_preserved', reference: 'weak_reference' }
/** How much of a reference sound the shot keeps, by what it is for. */
const AUDIO_RETENTION: Record<H3ReferenceAudio['use'], H3AudioRetention> = { voice: 'partially_copy', music: 'reference', copy: 'fully_copy' }

/** A pin's frame from a hole: a number is itself (within the shot), `mid` the middle frame, `end` the last frame (-1) or, for sound, the shot's last second. */
function frameOf(frame: number | 'mid' | 'end' | undefined, frames: number, sound: boolean): number {
  if (frame === 'mid') return Math.floor(frames / 2)
  if (frame === 'end') return sound ? Math.max(0, frames - H3_FPS) : -1
  if (frame === undefined || !Number.isFinite(frame)) return 0
  return Math.min(Math.max(0, Math.round(frame)), frames - 1)
}

/** The base's words, with a template's skeleton where the base has none yet: nothing the user wrote is replaced. */
function withSkeleton(base: H3Words, template: H3Words | undefined): H3Words {
  if (!template) return { ...base }
  // a copy, so a shot that edits its words never edits the template's
  const skeleton = structuredClone(template)
  return {
    style: base.style.trim() ? base.style : skeleton.style,
    shots: base.shots.length ? base.shots : skeleton.shots,
    speakers: base.speakers.length ? base.speakers : skeleton.speakers,
    lines: base.lines.length ? base.lines : skeleton.lines,
    soundscape: base.soundscape.trim() ? base.soundscape : skeleton.soundscape,
    music: base.music.trim() ? base.music : skeleton.music,
    summary: base.summary.trim() ? base.summary : skeleton.summary,
    embeddings: base.embeddings.length ? base.embeddings : skeleton.embeddings,
    raw: base.raw ?? skeleton.raw,
  }
}

/**
 * A template with its holes filled (`fills`: hole id → pool item key; a hole left out stays empty): the starting shot, without
 * sampling or seed. Each fill goes where its hole's role says: the exact first or last frame; a picture pinned at its frame; a
 * reference picture, video or audio with the retention its use usually wants; the take to continue (on References also its tail as
 * a reference video); the control video, the inpaint mask and its source. The length, canvas and words come from `base`, the
 * template's own length (a bridge's) over the base's; a pose rig takes the canvas as its size.
 */
export function fillTemplate(template: H3Template, fills: Record<string, string>, base: H3TemplateBase): Omit<H3Spec, 'sampling' | 'seed'> {
  const own = template.spec
  const frames = onGrid(own.frames ?? base.frames)
  const width = own.width ?? base.width
  const height = own.height ?? base.height
  const spec: Omit<H3Spec, 'sampling' | 'seed'> = {
    task: template.task,
    frames,
    width,
    height,
    first: own.first ?? null,
    last: own.last ?? null,
    pins: (own.pins ?? []).map((pin) => ({ ...pin })),
    audioPins: (own.audioPins ?? []).map((pin) => ({ ...pin })),
    pictures: (own.pictures ?? []).map((picture) => ({ ...picture })),
    videos: (own.videos ?? []).map((video) => ({ ...video, tail: video.tail ? { ...video.tail } : null })),
    audios: (own.audios ?? []).map((audio) => ({ ...audio })),
    continueFrom: own.continueFrom ? { ...own.continueFrom } : null,
    control: own.control ? structuredClone(own.control) : null,
    // the blocking track's layout is planned per shot, never by a template
    layout: own.layout ? structuredClone(own.layout) : null,
    words: withSkeleton(base.words, own.words),
  }
  const tail = base.tail ?? DEFAULT_TAIL
  /** The control a hole fills: the template's own, else a new one of the kind the hole is for. */
  const controlFor = (kind: 'video' | 'inpaint'): H3Control => {
    const current = spec.control
    if (kind === 'inpaint') {
      if (current?.type === 'inpaint') return current
      return { type: 'inpaint', source: { kind: 'video', key: '' }, mask: '', strength: 1, start: 0, end: 1 }
    }
    if (current && current.type !== 'inpaint' && current.source.kind === 'video') return current
    return { type: 'pose', source: { kind: 'video', key: '', preprocess: true }, strength: 1, start: 0, end: 1 }
  }

  for (const hole of template.holes) {
    const key = fills[hole.id]
    if (!key) continue
    switch (hole.role) {
      case 'first':
        spec.first = key
        // a seamless loop opens and closes on the same picture
        if (template.id === 'loop') spec.last = key
        break
      case 'last':
        spec.last = key
        break
      case 'pin':
        spec.pins.push({ key, frame: frameOf(hole.frame, frames, false), sound: false })
        break
      case 'picture':
        spec.pictures.push({ key, name: '', notes: '', retention: 'fully_preserved' })
        break
      case 'video': {
        const use = hole.use && VIDEO_USES.includes(hole.use) ? hole.use as H3ReferenceVideo['use'] : 'reference'
        spec.videos.push({ key, use, audio: use === 'edit' || use === 'continue', notes: '', retention: VIDEO_RETENTION[use], tail: use === 'continue' ? { ...tail } : null })
        break
      }
      case 'audio': {
        // with a frame the hole pins a line, a song or a sound there; without one it is a reference for the whole shot
        if (hole.frame !== undefined) {
          spec.audioPins.push({ key, frame: frameOf(hole.frame, frames, true) })
          break
        }
        const use = hole.use && AUDIO_USES.includes(hole.use) ? hole.use as H3ReferenceAudio['use'] : 'voice'
        const voices = spec.audios.filter((audio) => audio.use === 'voice').length
        spec.audios.push({ key, use, speaker: use === 'voice' ? `S${voices + 1}` : null, notes: '', retention: AUDIO_RETENTION[use] })
        break
      }
      case 'continue':
        spec.continueFrom = { key, frames: tailOnGrid(base.continueFrames ?? H3_CONTINUE_FRAMES), sound: true }
        // on the reference model the same take's tail goes in beside it as a reference video: that is what carries on with no jump
        if (template.task === 'references') spec.videos.push({ key, use: 'continue', audio: true, notes: 'the take this shot continues', retention: 'fully_preserved', tail: { ...tail } })
        break
      case 'control-video': {
        const control = controlFor('video')
        if (control.type !== 'inpaint' && control.source.kind === 'video') control.source.key = key
        spec.control = control
        break
      }
      case 'mask': {
        const control = controlFor('inpaint')
        if (control.type === 'inpaint') control.mask = key
        spec.control = control
        break
      }
      case 'source': {
        const control = controlFor('inpaint')
        if (control.type === 'inpaint') control.source = { kind: 'video', key }
        spec.control = control
        break
      }
    }
  }

  // one reference of each pool item: two holes that take the same picture (or a continue and a video hole) add it once
  const once = <T extends { key: string }>(list: T[]) => list.filter((entry, at) => list.findIndex((other) => other.key === entry.key) === at)
  spec.pictures = once(spec.pictures)
  spec.videos = once(spec.videos)
  spec.audios = once(spec.audios)

  // a pose rig is drawn on the canvas
  if (spec.control && spec.control.type !== 'inpaint' && spec.control.source.kind === 'rig') {
    spec.control.source.rig.width = width
    spec.control.source.rig.height = height
  }
  return spec
}
