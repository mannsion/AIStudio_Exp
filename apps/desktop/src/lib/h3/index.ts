/**
 * The H3 capability model: everything MiniMax H3 can take for one generation as data and pure code. The
 * spec (`types.ts`) is what a shot holds; `capability.ts` the limits and the table; `validate.ts` the hard limits; `notes.ts` what
 * is known about a combination and the warnings; `tokens.ts` what it costs the DiT; `prompt.ts` the exact prompt; `compile.ts` the
 * workflow and its parameters; `templates.ts` the starting shots; `presets.ts` the sampling a shot runs. `src/lib/video/cost.ts`
 * turns tokens into seconds. The shared `H3Clip` (src/lib/video/types.ts) is the subset Scratch uses until they move here.
 */
export * from './types'
export * from './grid'
export * from './capability'
export * from './validate'
export * from './notes'
export * from './tokens'
export * from './prompt'
export * from './compile'
export * from './templates'
export * from './presets'
export * from './readback'
