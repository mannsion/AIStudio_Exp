import type { ImageRunDeps, ImageRunRequest, SavedImage } from '../image-runs/runner'
import { ensureSupportStage } from '../image-runs/support'

/**
 * Finding a phrase in a picture with SAM 3.1, as Model Studio's Dissect does (`forge-features`): one image run whose output is
 * a black-and-white picture, white where the phrase is (all matches united; empty when SAM finds nothing). Its models are the
 * `image-analysis` stage of `models/comfyui.json`, fetched before the first run.
 */
export const SEGMENT_WORKFLOW = 'forge-features'
export const SEGMENT_STAGE = 'image-analysis'

export type SegmentInput = {
  ownerId: string
  /** A fresh id per attempt: Conductor answers a job id it has seen with that job. */
  outputId: string
  image: { name: string; bytes: Uint8Array }
  phrase: string
  /** How sure SAM must be (0–1): Model Studio's dissect threshold. */
  threshold: number
  /** Gets the mask as the PNG ComfyUI wrote; returns the picture it saved, if one. */
  complete: (mask: Uint8Array) => Promise<SavedImage | SavedImage[] | void>
  fail: ImageRunRequest['fail']
}

/** The image run that finds `phrase` in `image`. */
export function segmentRequest(input: SegmentInput): ImageRunRequest {
  return {
    ownerId: input.ownerId, outputId: input.outputId, kind: 'features',
    input: async () => ({ workflow: SEGMENT_WORKFLOW, parameters: { image: input.image, phrase: input.phrase.trim(), threshold: input.threshold } }),
    complete: async (mask) => await input.complete(mask),
    fail: input.fail,
  }
}

/**
 * The runner's `prepare` step for runs that find a phrase: SAM's stage first (downloaded with progress when missing); any
 * other workflow goes on to `then`. SAM needs no engine files of its own.
 */
export function segmentPrepare(then?: ImageRunDeps['prepare'], fetchStage: typeof ensureSupportStage = ensureSupportStage): NonNullable<ImageRunDeps['prepare']> {
  return async (input, signal, report) => {
    if (input.workflow !== SEGMENT_WORKFLOW) return await then?.(input, signal, report)
    await fetchStage('Cutout', SEGMENT_STAGE, signal, report)
    return {}
  }
}
