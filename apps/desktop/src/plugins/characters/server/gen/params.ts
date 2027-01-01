import { motionProblem, MOTION_WORDS_MAX } from '../../domain/motion'
import { registerStageParams, type ParamSpec } from '../../domain/params'

/**
 * The settings of the five generation stages, registered with domain/params.ts. Pure (it imports nothing but the params
 * structure and the motion rules), so the client's form can import it as the server does. Each one is read by its stage: design.ts,
 * views.ts, sculpt.ts, hair.ts, motion.ts.
 */

const SEED_HELP = 'A whole number repeats a run exactly; empty draws a new one.'

export const DESIGN_PARAMS: readonly ParamSpec[] = [
  { name: 'seed', type: 'text', default: '', maxLength: 10, label: 'Seed', help: SEED_HELP },
  { name: 'prompt', type: 'text', default: '', maxLength: 2000, label: 'Words', help: 'Your own words for the character in place of the brief\'s description. The T pose, adult, body and background words are still added.' },
]

export const VIEWS_PARAMS: readonly ParamSpec[] = [
  { name: 'seed', type: 'text', default: '', maxLength: 10, label: 'Seed', help: SEED_HELP },
  {
    name: 'headRing', type: 'boolean', default: true, label: 'Head ring',
    help: 'Also draws the head on its own from the portrait, ten views of the head and shoulders about five times larger, which the sculpt grafts onto the body\'s so the face gets its detail. Adds about ten minutes. Off, or with no portrait, only the body is drawn.',
  },
]

export const SCULPT_PARAMS: readonly ParamSpec[] = [
  { name: 'seed', type: 'text', default: '', maxLength: 10, label: 'Seed', help: SEED_HELP },
  { name: 'hi3d', type: 'boolean', default: false, label: 'Sharpen hands and feet', help: 'Hi3D redraws the hands and feet of the sculpt in finer detail. Off by default: the skin takes its hands and feet from the body carrier.' },
]

export const HAIR_PARAMS: readonly ParamSpec[] = [
  { name: 'seed', type: 'text', default: '', maxLength: 10, label: 'Seed', help: SEED_HELP },
  { name: 'steps', type: 'number', default: 50, min: 10, max: 100, step: 1, label: 'Steps', help: 'How many sampling steps the hair model takes to draw the cards. More is slower.' },
  { name: 'cfg', type: 'number', default: 2, min: 1, max: 6, step: 0.1, label: 'Guidance', help: 'How closely the hair model holds to the picture as it draws (its cfg).' },
]

export const MOTION_PARAMS: readonly ParamSpec[] = [
  { name: 'words', type: 'text', default: '', maxLength: MOTION_WORDS_MAX, label: 'What the character does', help: 'Plain words for the motion, such as "walks forward and waves with the right hand". The motion model (Kimodo) makes it from them, and the clip is named after them. Leave empty to follow a video instead.' },
  {
    name: 'from', type: 'choice', default: 'kimodo', label: 'Make the motion with',
    choices: [{ value: 'kimodo', label: 'Kimodo, from the words' }, { value: 'video-model', label: 'The video model: MiniMax H3 films her, mocap reads the film' }],
    help: 'Kimodo makes the motion straight from the words in about a minute, to the exact length and as a seamless cycle if asked, but only the kinds of motion it was trained on. The video model has MiniMax H3 film the character doing it (minutes, any action H3 can picture, four to fifteen seconds, not a cycle), then GEM-X or FlowHMR reads the motion from that film. A video path below is followed as it is, whatever this says.',
  },
  {
    name: 'mocap', type: 'choice', default: 'gemx', label: 'Video motion capture engine',
    choices: [{ value: 'gemx', label: 'GEM-X (body + fingers)' }, { value: 'flowhmr', label: 'FlowHMR (body only)' }],
    help: 'Which motion-capture engine reads a video or MiniMax H3 film. GEM-X recovers full 77-joint SOMA body and expressive hands/fingers with contact IK; FlowHMR recovers SMPL-H body motion.',
  },
  { name: 'seconds', type: 'number', default: 5, min: 1, max: 30, step: 0.5, label: 'Length', help: 'How many seconds the motion should last. The model makes 10 seconds at a time and chains longer ones. With the video model, four to fifteen seconds. Not used with a video: the clip is as long as the video.' },
  { name: 'loop', type: 'boolean', default: false, label: 'One seamless cycle', help: 'The motion is one cycle that repeats without a seam, such as a walk or an idle; it is cut out of a longer motion and at most 8 seconds. Kimodo only.' },
  { name: 'inPlace', type: 'boolean', default: true, label: 'Stay in place', help: 'Only for a cycle: the character stays where it is, as on a treadmill. Off, the cycle travels. A motion that is not a cycle always travels as the words say ("walks forward" walks forward).' },
  { name: 'physicsPolish', type: 'boolean', default: false, label: 'Physics polish (ProtoMotions 3)', help: 'Runs NVIDIA ProtoMotions 3 (Newton physics tracker) on Kimodo\'s motion for physically grounded balance and foot contacts. Kimodo only.' },
  { name: 'seed', type: 'text', default: '', maxLength: 10, label: 'Seed', help: SEED_HELP },
  { name: 'video', type: 'text', default: '', maxLength: 300, label: 'Video', help: 'Instead of words: the path of a video in the workspace\'s video area (video/…), which the video mocap engine follows to recover the motion. Words or a video, not both.' },
]

registerStageParams('design', DESIGN_PARAMS)
registerStageParams('views', VIEWS_PARAMS)
registerStageParams('sculpt', SCULPT_PARAMS)
registerStageParams('hair', HAIR_PARAMS)
registerStageParams('motion', MOTION_PARAMS, motionProblem)
