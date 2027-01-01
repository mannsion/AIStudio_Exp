import type { StageExecutor } from '../../contracts/runner'
import { runFileOf } from '../../domain/files'
import { runMold } from './grow'

/** A sculpt brought in as a file: kept as the run's `sculpt.glb`, then its mold is made from it like a generated one. */
export function importedSculpt(bytes: Uint8Array, name: string): StageExecutor {
  return async (context) => {
    const step = context.step('Brought in a sculpt', 'app')
    step.log(`${name} (${bytes.byteLength} bytes)`)
    await context.write(runFileOf('sculpt.glb'), bytes)
    step.done()
    return await runMold(context, bytes)
  }
}
