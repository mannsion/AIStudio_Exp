/** Live state of one ComfyUI image run, sent to the UI as `image.run` events (its wire shape is the backplane contract's). Heroes and image sessions share it. */
export type { ImageJob } from '../../../../../infrastructure/conductor/backplane/contract'

/** What a run's workflow output is collected as: pictures (`images`), binary trace files with a companion JSON (`traces`), or output file descriptors only (`files`, never fetched). */
export type RunOutputKind = 'images' | 'traces' | 'files'

/** One output file of a finished run (Conductor's `JobOutputItem` with its bytes; `bytes` is null for a `files` output, `companion` is the trace's JSON). */
export type RunOutput = { index: number; filename: string; subfolder: string; type: string; size?: number; bytes: Uint8Array | null; companion: Uint8Array | null }
