import type { AgentDocs } from '../agent-docs/docs'
import type { ActiveImageEngine, ActiveImageInference, ActiveLora, EngineSizes, ModelDocs } from './config'
import { treeLabel } from './loras'
import { profileWarnings, recipeKind, recipeSampling, resolveRecipe } from './recipe'
import { wordsIn } from './prompt'
import { modelLookOf, outputSize, upscalerLabel } from './refine'
import { cardPromptingOf, loraPolicyOf } from './agent-use'

/**
 * What an agent is told about the image engine it runs with: the templates of
 * the agent doc engines/guide filled in from the active engine, preset and
 * LoRA stack (their own rules come from the engine and preset docs). Toolsets
 * put these into their instructions and tool descriptions.
 */
const GUIDE = 'engines/guide'

/** The most of a prompt an engine reads, in words an agent can aim by; null without a cap. */
const promptCap = (tokens: number | undefined) => tokens ? `${tokens.toLocaleString('en-US')} tokens (about ${wordsIn(tokens)} words)` : null

const bullets = (lines: readonly string[]) => lines.map((line) => `- ${line}`).join('\n')

/** "4:3" from 2400×1792 (reduced by their gcd); "1:1" for a square. */
function aspectLabel(width: number, height: number): string {
  const gcd = (a: number, b: number): number => (b === 0 ? a : gcd(b, a % b))
  const divisor = gcd(width, height) || 1
  return `${width / divisor}:${height / divisor}`
}

/** The guide's `sizes` value: every size Weightroom recommends for the active model, with its basis; no bundled fallback. */
function sizesGuide(sizes: ActiveImageEngine['sizes']): string {
  if (!sizes) return 'No size is known for this model yet; set one in /config → Size.'
  const listed = (pairs: readonly (readonly [number, number])[]) => pairs.map(([width, height]) => `${width}×${height} (${aspectLabel(width, height)})`).join(', ')
  // an engine's default size class first (fast), then the model's own full sizes (slower; for detail or a large picture)
  const quick = (sizes as EngineSizes).quick
  if (quick === undefined || quick >= sizes.sizes.length) return `${listed(sizes.sizes)} — from ${sizes.basis}`
  return `${listed(sizes.sizes.slice(0, quick))}; full size, slower: ${listed(sizes.sizes.slice(quick))} — from ${sizes.basis}`
}

/** A LoRA's title (falling back to its file basename), from the active stack's resolved docs. */
function loraTitle(loras: readonly ActiveLora[]): (name: string) => string {
  const byName = new Map(loras.map((lora) => [lora.name, lora.title]))
  return (name) => byName.get(name) ?? name.split('/').pop()!
}

/** "SDXL · Nova Anime XL (Illustrious XL prompting) · base A@0.8 → group(B 70% + C 30%)@0.9 · second pass ×1.5 · face pass": a label, also shown in the UI. */
export function engineSummary(active: ActiveImageEngine): string {
  const engine = active.definition
  const model = active.model.title ?? active.model.name ?? 'its default model'
  const prompting = active.preset.families.length ? ` (${active.preset.label} prompting)` : ''
  const stack = treeLabel(active.loraTree, loraTitle(active.loras))
  const lora = stack ? ` · ${stack}` : ''
  const vae = active.vae ? ` · VAE ${active.vae.title ?? active.vae.name}` : ''
  const pass = active.refine ? ` · second pass ×${active.refine.scale}` : ''
  const face = active.face ? ' · face pass' : ''
  return `${engine.label} · ${model}${prompting}${lora}${vae}${pass}${face}`
}

/** Each LoRA of a stack, in order, as "- title at strength (trigger words: …)" lines, for the guide's `loras`/`edit_loras`. */
function loraLines(loras: readonly ActiveLora[]): string {
  return loras.map((lora) => `- ${lora.title ?? lora.name} at ${lora.strength}${lora.triggerWords.length ? ` (trigger words: ${lora.triggerWords.join(', ')})` : ''}`).join('\n')
}

/** Whether edits run with something other than the generation engine, model and LoRA. */
export function editsSeparately(active: ActiveImageInference): boolean {
  return engineSummary(active.edit) !== engineSummary(active)
}

/** Example prompts as a numbered list, each with its negative prompt, settings and LoRAs when known. */
export function exampleList(examples: ModelDocs['examples']): string {
  return examples.map((example, index) => `${index + 1}. ${example.prompt}${example.negative ? `\n   negative: ${example.negative}` : ''}${example.settings ? `\n   (${example.settings})` : ''}${example.loras?.length ? `\n   LoRAs: ${example.loras.join(', ')}` : ''}`).join('\n')
}

/** "Merged in AIStudio from: A (base), B (model; trigger words: x), using TIES k 0.2.": what a model made here is, for the top of its page. */
export function lineageLine(lineage: ModelDocs['lineage']): string {
  if (!lineage?.parents.length) return ''
  const parents = lineage.parents.map((parent) => `${parent.name} (${parent.role}${parent.triggerWords.length ? `; trigger words: ${parent.triggerWords.join(', ')}` : ''})`).join(', ')
  return lineage.via === 'merge'
    ? `Merged in AIStudio from: ${parents}${lineage.method ? `, using ${lineage.method}` : ''}.`
    : `Forged in AIStudio from: ${parents}.`
}

/** The model assistant's notes as guide bullets: `[verdict] topic: text`, then its prompting and strength. */
function notesList(notes: ModelDocs['notes'] | undefined): string {
  return (notes ?? []).map((note) => `- [${note.verdict}] ${note.topic}: ${note.text}${note.prompting ? ` Prompting: ${note.prompting}` : ''}${note.strength !== null && note.strength !== undefined ? ` Strength: ${note.strength}` : ''}`).join('\n')
}

/** A model page's values for the guide's Model docs and LoRA docs sections: the whole page, its facts, and its first examples. */
function pageValues(found: ModelDocs, docs: AgentDocs) {
  const lineage = lineageLine(found.lineage)
  return {
    text: lineage ? `${lineage}${found.text ? `\n${found.text}` : ''}` : found.text, base_model: found.baseModel, trigger_words: found.triggerWords.join(', '), tags: found.tags.join(', '),
    examples: exampleList(found.examples.slice(0, docs.policies.models.guideExamples)),
    more_examples: Math.max(0, found.examples.length - docs.policies.models.guideExamples), notes: notesList(found.notes), learned: learnedLines(found.learned),
  }
}

/** The assistant's profile as lines: what the model is, how to prompt it, its trigger words, its warnings; empty without one. */
function learnedLines(learned: ModelDocs['learned'] | undefined): string {
  if (!learned) return ''
  return [
    learned.summary ? `- What it is: ${learned.summary}` : '',
    learned.promptStyle ? `- How to prompt it: ${learned.promptStyle}` : '',
    learned.triggerWords.length ? `- Trigger words: ${learned.triggerWords.join(', ')}` : '',
    ...learned.warnings.map((warning) => `- Warning: ${warning}`),
  ].filter(Boolean).join('\n')
}

/** Every LoRA in the stack with its model page (Weightroom), joined. */
function loraDocsGuide(loras: readonly ActiveLora[], docs: AgentDocs): string {
  return loras.filter((lora) => lora.docs)
    .map((lora) => docs.render(GUIDE, 'LoRA docs', { lora: lora.title ?? lora.name, ...pageValues(lora.docs!, docs) }))
    .join('\n\n')
}

/** Every LoRA in the stack with rules learned in this workspace, as "  For LoRA "x": - rule" blocks. */
function loraRulesBullets(loras: readonly ActiveLora[]): string {
  return loras.filter((lora) => lora.learned?.length)
    .map((lora) => `  For LoRA "${lora.title ?? lora.name}":\n${lora.learned!.map((rule) => `    - ${rule}`).join('\n')}`)
    .join('\n')
}

/** The model's own page (Weightroom), when the server added it. */
function modelDocsGuide(model: ActiveImageEngine['model'], docs: AgentDocs): string {
  if (!model.docs) return ''
  return docs.render(GUIDE, 'Model docs', { model: model.title ?? model.name, ...pageValues(model.docs, docs) })
}

/**
 * What every run of this choice sends besides prompt, size, steps and seed: the preset's sampling over the workflow's own
 * defaults (`active.sampling`) with the recipe's sampler, cfg and named scheduler over them where the generation workflow takes
 * the recipe (the same `recipeSampling` the plan sends), so the guide shows what runs.
 */
function runSampling(active: ActiveImageInference): Record<string, string | number> {
  const kind = recipeKind(active, active.definition.workflows.generate)
  if (!kind) return active.sampling
  const { kept: _kept, ...recipe } = recipeSampling(active, resolveRecipe(active), kind)
  return { ...active.sampling, ...recipe }
}

/**
 * Whether generation takes a negative prompt: the engine's guidance, or a generate workflow that declares a `negative` parameter
 * (Qwen-Image: `negativeWorkflows`, set by the server beside `sigmaWorkflows`).
 */
export function takesNegative(active: Pick<ActiveImageEngine, 'definition'> & { negativeWorkflows?: string[] }): boolean {
  return active.definition.guidance || Boolean(active.negativeWorkflows?.includes(active.definition.workflows.generate))
}

/** The negative every run sends when the agent writes none: the recipe's own (a model's or LoRA's page), else the preset's tags. */
export function defaultNegative(active: ActiveImageInference): string {
  const tags = active.preset.negativeTags
  return resolveRecipe(active).negative ?? (Array.isArray(tags) ? tags.join(', ') : tags)
}

/** The sampling warnings of the recipe (verbatim) and the profiles' warnings, each once: the agent tells the user. */
export function samplingWarnings(active: ActiveImageInference): string[] {
  return [...new Set([...(resolveRecipe(active).warnings ?? []), ...profileWarnings(active)])]
}

/** The recipe the guide states, when a step count resolves: steps, sampler, cfg, scheduler and where they come from, in plain words. */
function recipeValues(active: ActiveImageInference) {
  const recipe = resolveRecipe(active)
  const kind = recipeKind(active, active.definition.workflows.generate)
  const sampling = runSampling(active)
  // only what the model assistant found on the models' own pages (quoted, checked), never a guess from names
  const lines = samplingWarnings(active)
  return {
    recipe: recipe.steps != null && kind !== null, recipe_steps: recipe.steps, recipe_sampler: kind ? sampling.sampler ?? null : null, recipe_cfg: kind ? sampling.cfg ?? null : null,
    recipe_scheduler: kind === 'scheduler' && typeof sampling.scheduler === 'string' && recipe.schedule?.kind === 'scheduler' ? sampling.scheduler : null, recipe_exact: kind === 'sigmas',
    recipe_basis: recipe.basisLabel, recipe_warnings: lines.map((line) => `  - ${line}`).join('\n'),
  }
}

/**
 * `size` is the size this place's runs use when one asks for none (a session's effective /config Size, resolved as its runs
 * resolve it); left out, the guide names no size and the State says it. With a second pass the guide also says how large the
 * images come out (`size` enlarged by it), when the size is known.
 */
export function generationGuide(active: ActiveImageInference, docs: AgentDocs, size?: { width: number; height: number } | null): string {
  const engine = active.definition
  const preset = active.preset
  const refine = active.refine ?? null
  const face = active.face ?? null
  const values = recipeValues(active)
  const output = (() => { try { return refine && size ? outputSize(size, refine, docs.policies.images.dimensions) : null } catch { return null } })()
  return docs.render(GUIDE, 'Generation', {
    summary: engineSummary(active), preset_label: preset.label, engine_label: engine.label,
    rules: bullets(preset.rules), quality_tags: preset.qualityTags,
    loras: loraLines(active.loras), tree: treeLabel(active.loraTree, loraTitle(active.loras)), lora_edits: !editsSeparately(active),
    guidance: takesNegative(active), negative_default: defaultNegative(active), negative_tags: preset.negativeTags, example: preset.example ?? null,
    sizes: sizesGuide(active.sizes), size: size ? `${size.width}×${size.height}` : null,
    refine: !!refine, refine_scale: refine?.scale ?? null, refine_strength: refine?.strength ?? null, refine_upscaler: refine ? upscalerLabel(refine.upscaler, modelLookOf(active)) : null,
    face: !!face, face_strength: face?.strength ?? null,
    output_size: output ? `${output.width}×${output.height}` : null,
    video_sizes: ((active.sizes as EngineSizes | null)?.video ?? []).map((size) => `${size.width}×${size.height} (${size.aspect})`).join(', ') || null,
    lora_docs: loraDocsGuide(active.loras, docs), model_docs: modelDocsGuide(active.model, docs), clip_skip: active.clipSkip,
    // the user's own words on prompting from the card, and the LoRA policy the agent works under (agent-use.ts)
    card_prompting: cardPromptingOf(active.agent) || null,
    loras_free: loraPolicyOf(active.agent) === 'free', loras_keep: loraPolicyOf(active.agent) === 'keep', loras_none: loraPolicyOf(active.agent) === 'none',
    // on a named-scheduler workflow a model's own recipe steps are the recipe line's, not the preset's (which they replace)
    steps: values.recipe && !values.recipe_exact && ['model', 'turbo-lora'].includes(resolveRecipe(active).basis) ? null : active.steps,
    about: [active.text.description, preset.about].filter(Boolean).join('\n'),
    sampling: Object.entries(runSampling(active)).filter(([key]) => key !== 'steps' || !active.steps).map(([key, value]) => `${key.replace(/_/g, ' ')} ${value}`).join(', '),
    model_rules: active.model.learned?.map((rule) => `  - ${rule}`).join('\n') ?? '',
    lora_rules: loraRulesBullets(active.loras),
    prompt_cap: promptCap(engine.promptTokens),
    ...values,
  })
}

export function editGuide(active: ActiveImageInference, docs: AgentDocs): string {
  const choice = active.edit
  const engine = choice.definition
  const editing = engine.editing
  const separate = editsSeparately(active)
  return docs.render(GUIDE, 'Edits', {
    edit_engine_label: engine.label, edit_usage: choice.text.editing.usage, edit_rules: bullets(choice.text.editing.rules),
    engine_label: active.definition.label, separate, edit_summary: engineSummary(choice),
    plain_instructions: separate && choice.engine !== active.engine && editing.mode === 'instruction' && active.preset.style !== 'prose',
    edit_loras: separate ? loraLines(choice.loras) : '',
    edit_tree: separate ? treeLabel(choice.loraTree, loraTitle(choice.loras)) : '',
    denoise: editing.mode === 'img2img',
    denoise_min: editing.mode === 'img2img' ? editing.denoise.min : null,
    denoise_max: editing.mode === 'img2img' ? editing.denoise.max : null,
    denoise_default: editing.mode === 'img2img' ? editing.denoise.default : null,
    edit_lora_docs: choice.loras !== active.loras ? loraDocsGuide(choice.loras, docs) : '',
    edit_prompt_cap: editing.mode === 'instruction' ? promptCap(engine.promptTokens) : null,
  })
}

/** How tool descriptions name the prompt format (engines/guide › Prompt kind). */
export function promptKind(active: ActiveImageInference, docs: AgentDocs): string {
  const style = active.preset.style
  return docs.render(GUIDE, 'Prompt kind', { tags: style === 'tags', phrases: style === 'phrases', prose: style === 'prose' })
}
