/** present: in weightroom's view · downloading/waiting/paused: a weightroom job has it · missing: not there yet · failed: its last download failed · unknown: weightroom did not answer */
export type ModelState = 'present' | 'downloading' | 'waiting' | 'paused' | 'missing' | 'failed' | 'unknown'

export type ModelProgress = {
  bytesDone: number
  bytesTotal: number | null
  /** bytes per second */
  speed: number
  /** seconds left, when known */
  eta: number | null
  /** what weightroom is doing (downloading, hashing, verifying, …) */
  stage: string
}

export type GateGroup = 'image' | 'mesh' | 'video' | 'vision'

export type GateModel = {
  /** `<view>:<folder>/<name>`, stable across polls */
  key: string
  group: GateGroup
  title: string
  state: ModelState
  progress: ModelProgress | null
  error: string | null
  /** Opaque Weightroom job identity for explicit pause/resume/cancel controls. */
  jobId?: string
}
