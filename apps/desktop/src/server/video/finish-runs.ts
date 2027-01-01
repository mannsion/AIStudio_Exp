import { FACE_STAGE } from '~/lib/image-inference/face'

/** One ComfyUI run over a finished take: an audio-only re-render, a face pass, the latent upscale, a frame interpolation or a video upscale, as the workflow and its parameters. */
export type TakeRun = {
  workflow: 'minimax-h3-audio-refine' | 'minimax-h3-face-refine' | 'minimax-h3-refine' | 'minimax-h3-interpolate' | 'minimax-h3-video-upscale'
  params: Record<string, string | number | boolean | { name: string; strength: number }[]>
  /** the `models/comfyui.json` stages the run fetches first (the face pass's detector and SAM checkpoint, the interpolation's or the upscale's model); none: the take's own files are all it loads */
  stages?: string[]
  /** the run's frames come at a faster rate than its take (120 fps for 60): the media service re-times them to `output.fps`, dropping every second frame and keeping the sound */
  retime?: boolean
  /** the clip the run makes: its size, frame count and rate (the new take's facts) */
  output: { width: number; height: number; frames: number; fps: number }
}

/** The stage of `models/comfyui.json` holding the SAM ViT-B checkpoint the face pass masks each face with (H3 Face Mask through Impact Pack's SAMLoader). */
export const FACE_MASK_STAGE = 'face-mask'
/** What the face pass fetches before it runs: the face detector (the image face pass's stage) and the SAM checkpoint. */
export const FACE_REFINE_STAGES: readonly string[] = [FACE_STAGE, FACE_MASK_STAGE]
