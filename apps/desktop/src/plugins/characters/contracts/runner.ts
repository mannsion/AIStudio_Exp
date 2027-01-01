/**
 * How a stage's code runs inside the plugin's runner (server only). The runner owns runs, steps, files, staleness, cancellation
 * and live state; a stage is one function that does the work through this context and returns what it made.
 */

import type { Character, FileKind, Gate, Json, Lane, LayerId, Metric, Run, RunFile, StageId } from './types'

export interface StepHandle {
  /** 0–1, with what it is doing now. */
  progress(fraction: number | null, note?: string): void
  log(line: string): void
  /** Conductor's job id, once known, so the queue and the step line up. */
  job(id: string): void
  /** A picture or mesh to show while the step works (already written inside the run's folder). */
  preview(file: { path: string; kind: FileKind; label: string; layer?: LayerId | null }): void
  done(note?: string): void
}

export interface StageContext {
  character: Character
  run: Run
  params: Record<string, Json>
  /** The workspace the run writes into (its store id): Conductor jobs are submitted under it. */
  workspaceId: string
  /** Who asked for the run. */
  by: Run['by']
  /** Aborted when the run is cancelled or the character is deleted. Every wait and job must observe it. */
  signal: AbortSignal
  /** The picked run of an upstream stage and a reader for its files. Throws in words when the stage has none. */
  upstream(stage: StageId): { run: Run; read(path: string): Promise<Uint8Array>; file(role: string): RunFile }
  /**
   * A run an upstream run was made from (its `from`), followed through `further` stages in turn, with a reader for its files, or null
   * when one on the way is gone: the views a sculpt was made from (`madeFrom('sculpt', 'views')`), the design those views were made
   * from (`madeFrom('sculpt', 'views', 'design')`). Throws in words when `upstream` is not upstream of this stage.
   */
  madeFrom(upstream: StageId, stage: StageId, ...further: StageId[]): { run: Run; read(path: string): Promise<Uint8Array> } | null
  /**
   * A file of the workspace outside this character's folder, at most `maxBytes` (a video of the Video plugin's area, which Motion
   * follows). Throws in words when it is not there.
   */
  workspaceFile(path: string, maxBytes: number): Promise<Uint8Array>
  /** Writes a file into this run's folder and records it. */
  write(file: Omit<RunFile, 'bytes'>, bytes: Uint8Array): Promise<RunFile>
  /**
   * Writes a passing file into this run's `live/` folder without recording it (a live part of a mesh as it is solved, shown with
   * `StepHandle.preview`). The folder is removed when the run ends.
   */
  writeLive(path: string, bytes: Uint8Array): Promise<void>
  /** Starts a visible step. Steps show in the order they start; one runs at a time unless the stage says otherwise. */
  step(label: string, lane: Lane): StepHandle
}

export interface StageResult {
  metrics: Metric[]
  gates: Gate[]
}

/** A stage. It throws an Error whose message says what went wrong in words; the runner records it on the run and the step. */
export type StageExecutor = (context: StageContext) => Promise<StageResult>
