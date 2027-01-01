/**
 * MiniMax H3's sampling as its speed weights need it, whatever model and LoRAs a run uses: one rule set for every place that
 * renders H3 (Video › Scratch through `planH3Run`, Scripts through `compileSpec`). Sources (2026-10-21):
 * lightx2v's Minimax-h3-Turbo releases (discussions 42, 48, 51, 52, and 57 for the 2026-10-20 files: FL2V shift 6/3, Ref2V 12/3; sampled with res_multistep/simple, as the
 * modes ran them before 2026-10-21: plain Euler at 4 and 8 steps thinned the sound, measured that day), FastVideo's FastH3
 * (8 fixed steps, res_multistep, simple, shift 10/3), DMAD (4 steps, lcm, simple, shift 12/2), Comfy's H3 docs ("audio needs 12+
 * steps"), and the concept LoRAs' own cards (HMNSFW: 12 steps with the Turbo LoRA at 0.5; DR34ML4Y: turbo pulls NSFW off and
 * thins the sound). What the user set themselves (`fixed`) always stands.
 */

export type H3Shift = { video: number; audio: number }
export type H3RunSampling = { steps: number; sampler: string; scheduler: string; shift: H3Shift | null; loras: { name: string; strength: number }[] }
/** The fields the user set themselves: they are never changed. */
export type H3Fixed = Partial<Record<'steps' | 'sampler' | 'scheduler' | 'shift', boolean>>
/** What the library knows of a LoRA: the steps its own examples or card use (Weightroom `recipeSteps`). */
export type H3LoraRecipe = { name: string; recipeSteps?: number | null }

type Speed = { test: RegExp; steps: number; sampler: string; scheduler: string; shift: H3Shift; fixedSteps?: boolean; label: string }

/** Speed weights by file name, most specific first. */
const SPEED: readonly Speed[] = [
  { test: /fasth3/i, steps: 8, sampler: 'res_multistep', scheduler: 'simple', shift: { video: 10, audio: 3 }, fixedSteps: true, label: 'FastH3 (8 fixed steps, res_multistep, shift 10/3)' },
  { test: /dmad/i, steps: 4, sampler: 'lcm', scheduler: 'simple', shift: { video: 12, audio: 2 }, label: 'DMAD 4-step (lcm, shift 12/2)' },
  { test: /ref2v.*4[\s_-]*step/i, steps: 4, sampler: 'res_multistep', scheduler: 'simple', shift: { video: 12, audio: 3 }, label: 'the Ref2V 4-step turbo (res_multistep, shift 12/3)' },
  { test: /4[\s_-]*step/i, steps: 4, sampler: 'res_multistep', scheduler: 'simple', shift: { video: 6, audio: 3 }, label: 'the FL2V 4-step turbo (res_multistep, shift 6/3)' },
  { test: /ref2v.*(?:8[\s_-]*step|turbo|lightx2v)/i, steps: 8, sampler: 'res_multistep', scheduler: 'simple', shift: { video: 12, audio: 3 }, label: 'the Ref2V 8-step turbo (res_multistep, shift 12/3)' },
  { test: /8[\s_-]*step|turbo|lightx2v|distill/i, steps: 8, sampler: 'res_multistep', scheduler: 'simple', shift: { video: 6, audio: 3 }, label: 'the 8-step turbo (res_multistep, shift 6/3)' },
]

/** A LoRA that is no speed LoRA but the anti-burn fix: it changes nothing about sampling. */
const NEUTRAL = /antiburn|anti[\s_-]*burn/i
/** With concept LoRAs on a turbo LoRA: the turbo at this strength at most, and at least this many steps (sound needs 12+). */
const CONCEPT_TURBO_STRENGTH = 0.55
const CONCEPT_STEPS = 12

const speedOf = (name: string) => SPEED.find((item) => item.test.test(name.split('/').pop() ?? name)) ?? null

/**
 * The first speed LoRA of a stack (FastH3 and DMAD are checkpoints, not LoRAs) split from the rest: the workflows load it through
 * Larryvrh's MiniMaxH3TurboLoRA bypass node (`turbo_lora`, `turbo_lora_strength`) and the others through the `loras` chain.
 */
export function h3SplitTurbo<T extends { name: string; strength: number }>(loras: readonly T[]): { turbo: T | null; rest: T[] } {
  // Measured 2026-10-21 on the int8 ConvRot pruned checkpoints: the bypass node finds the backbone modules but builds no adapter
  // ("416 backbone modules, 0 bypass adapters, 0 injections", is_injected=False), so the take runs the undistilled base at 4 or 8
  // steps with no turbo at all: broken sound and picture. The speed LoRA stays in the LoRA chain (LoraLoaderModelOnly), which
  // applies it; the turbo nodes prune away while nothing is split out here.
  return { turbo: null, rest: [...loras] }
}

/**
 * The run's sampling made right for its weights, with a plain note per change. A speed LoRA (or a distilled checkpoint) sets its
 * steps, sampler, scheduler and shifts; concept LoRAs on a turbo LoRA get the turbo at half strength and 12+ steps; on the full
 * model a concept LoRA's own recipe raises the steps. Fields in `fixed` are the user's and stay as set.
 */
export function h3Tuned(model: string, run: H3RunSampling, fixed: H3Fixed = {}, recipes: readonly H3LoraRecipe[] = []): { run: H3RunSampling; notes: string[] } {
  const notes: string[] = []
  const next: H3RunSampling = { ...run, loras: run.loras.map((lora) => ({ ...lora })) }
  const speedLora = next.loras.find((lora) => speedOf(lora.name))
  const speed = speedLora ? speedOf(speedLora.name)! : speedOf(model)
  const concepts = next.loras.filter((lora) => !speedOf(lora.name) && !NEUTRAL.test(lora.name))
  const set = <K extends 'steps' | 'sampler' | 'scheduler'>(key: K, value: H3RunSampling[K], why: string) => {
    if (fixed[key] || next[key] === value) return
    notes.push(`${key} ${String(next[key])} → ${String(value)}: ${why}.`)
    next[key] = value
  }
  if (speed) {
    set('sampler', speed.sampler, `${speed.label} runs it`)
    set('scheduler', speed.scheduler, `${speed.label} runs it`)
    if (!fixed.shift && JSON.stringify(next.shift) !== JSON.stringify(speed.shift)) {
      notes.push(`shift → ${speed.shift.video}/${speed.shift.audio}: ${speed.label} runs it.`)
      next.shift = { ...speed.shift }
    }
    if (concepts.length && speedLora && !speed.fixedSteps && fixed.steps) {
      // the user fixed the steps: the turbo stays at its strength (less turbo only works with more steps)
      notes.push(`Concept LoRAs on a turbo LoRA at ${next.steps} fixed steps: the turbo stays at ${speedLora.strength} (less turbo needs 12+ steps).`)
    } else if (concepts.length && speedLora && !speed.fixedSteps) {
      // concept LoRAs were trained on the full model: less turbo and more steps keep their look and the sound
      if (speedLora.strength > CONCEPT_TURBO_STRENGTH) {
        notes.push(`${speedLora.name.split('/').pop()} ${speedLora.strength} → ${CONCEPT_TURBO_STRENGTH}: concept LoRAs on a turbo LoRA keep their look and sound with less turbo.`)
        speedLora.strength = CONCEPT_TURBO_STRENGTH
      }
      set('steps', Math.max(CONCEPT_STEPS, speed.steps), 'concept LoRAs on a turbo LoRA need 12+ steps (H3\'s sound does)')
    } else {
      set('steps', speed.steps, speed.fixedSteps ? `${speed.label}: another count degrades it` : `${speed.label} is trained for it`)
    }
    if (concepts.length && !speedLora) notes.push(`Concept LoRAs on a distilled checkpoint (${model.split('/').pop()}) pull it off its look and thin the sound; the full model with Turbo NSFW keeps both.`)
  } else if (concepts.length) {
    // the full model: a concept LoRA whose own recipe asks for more steps gets them
    const wanted = Math.max(0, ...concepts.map((lora) => recipes.find((recipe) => recipe.name === lora.name)?.recipeSteps ?? 0))
    if (wanted > next.steps) set('steps', wanted, 'a LoRA\'s own recipe asks for it')
  }
  return { run: next, notes }
}
