/**
 * The shared LoRA-stack mechanism (see the shared contract): a "blend" of two LoRAs is just two entries whose
 * strengths split a total, so one LoRA, a blend of two and a chain of several are the same `{ name, strength }[]`.
 * This module is read by every place that builds or replays a run's `loras` parameter.
 */
export type LoraEntry = { name: string; strength: number }
/** A run's recorded non-image workflow parameters: plain values, and the LoRA stack (`loras`). */
export type RunParameters = Record<string, string | number | boolean | LoraEntry[]>

/**
 * A LoRA tree: an ordered chain of steps, each a single base LoRA or a merged group of any size whose members
 * share the group's strength. `flattenLoras` turns a tree into the flat `LoraEntry[]` workflows actually take.
 */
export type LoraStep =
  | { kind: 'base'; name: string; strength: number | null }
  | { kind: 'group'; strength: number | null; members: { name: string; share: number }[] }

function round2(value: number): number {
  return Math.round(value * 100) / 100
}

/**
 * The flat loader entries a tree resolves to: a base step's own strength, a group member's share × the group's strength.
 * A null strength follows the LoRA's page: `follow` gives the page's number for a name (resolved trees have none left);
 * without one it is `fallback`.
 */
export function flattenLoras(steps: readonly LoraStep[], fallback = 1, follow?: (name: string) => number | null | undefined): LoraEntry[] {
  const own = (name: string, strength: number | null) => strength ?? follow?.(name) ?? fallback
  return steps.flatMap((step) => step.kind === 'base'
    ? [{ name: step.name, strength: own(step.name, step.strength) }]
    : step.members.map((member) => ({ name: member.name, strength: round2(member.share * (step.strength ?? follow?.(member.name) ?? fallback)) })))
}

/**
 * The one-time upgrade of stored LoRA steps: a strength of exactly 1 was the old hard default, so it becomes null (follow the
 * LoRA's page). `loraStrengthFollows: true` marks a document done (a 1 typed afterwards stays); a value without `loras` is
 * returned as it is. An `edit` engine choice carrying its own `loras` is upgraded the same way.
 */
export function followLoraStrengths<T extends { loras?: LoraStep[]; loraStrengthFollows?: boolean; edit?: unknown }>(value: T): T {
  let next: T = value
  if (value.loras && !value.loraStrengthFollows) {
    next = { ...value, loras: value.loras.map((step): LoraStep => step.strength === 1 ? { ...step, strength: null } : step), loraStrengthFollows: true }
  }
  const edit = value.edit as { use?: string; loras?: LoraStep[]; loraStrengthFollows?: boolean } | undefined
  if (edit?.use === 'engine' && edit.loras && !edit.loraStrengthFollows) next = { ...next, edit: followLoraStrengths(edit) }
  return next
}

/** Every LoRA name in the tree, in order (a base step's name, then a group's members in order). */
export function loraNames(steps: readonly LoraStep[]): string[] {
  return steps.flatMap((step) => step.kind === 'base' ? [step.name] : step.members.map((member) => member.name))
}

/** "base A@0.8 → group(B 70% + C 30%)@0.9 → base D@0.5"; '' for none. */
export function treeLabel(steps: readonly LoraStep[], title: (name: string) => string = (name) => name.split('/').pop()!): string {
  if (!steps.length) return ''
  return steps.map((step) => step.kind === 'base'
    ? `base ${title(step.name)}@${step.strength ?? 'page'}`
    : `group(${step.members.map((member) => `${title(member.name)} ${Math.round(member.share * 100)}%`).join(' + ')})@${step.strength ?? 'page'}`,
  ).join(' → ')
}

/**
 * Normalizes shares to sum to 1, in the given count's order; equal shares when `text` is empty. "70,30" and "0.7,0.3"
 * are both accepted. Throws when the number of shares is not the number of LoRAs (a missing share is never a silent 0).
 */
export function parseShares(text: string, count: number): number[] {
  const clean = text.trim()
  if (!clean) return Array.from({ length: count }, () => round2(1 / count))
  const raw = clean.split(',').map((part) => Number(part.trim())).map((value) => Number.isFinite(value) && value > 0 ? value : 0)
  if (raw.length !== count) throw new Error(`shares has ${raw.length} ${raw.length === 1 ? 'value' : 'values'} for ${count} LoRAs: give one per LoRA, in order, or leave it out for equal shares.`)
  const values = raw
  const total = values.reduce((sum, value) => sum + value, 0)
  if (!total) return Array.from({ length: count }, () => round2(1 / count))
  return values.map((value) => round2(value / total))
}

/** Position is 1-based (as tools and the State use it); omitted appends to the end. Rejects a name already in the tree. */
function insertAt<T>(steps: readonly T[], step: T, position?: number): T[] {
  const next = [...steps]
  const index = position === undefined ? next.length : Math.max(0, Math.min(next.length, position - 1))
  next.splice(index, 0, step)
  return next
}

/** A base LoRA step added at `position` (1-based; end when omitted). Throws if the name is already in the tree. */
export function addBase(steps: LoraStep[], name: string, strength: number | null, position?: number): LoraStep[] {
  if (loraNames(steps).includes(name)) throw new Error(`LoRA "${name}" is already in the tree: change its strength with set_lora_step, or remove it first.`)
  return insertAt(steps, { kind: 'base', name, strength }, position)
}

/** A merged group step added at `position` (1-based; end when omitted). Shares are normalized to sum to 1. Throws on a duplicate or empty name. */
export function addGroup(steps: LoraStep[], members: { name: string; share: number }[], strength: number | null, position?: number): LoraStep[] {
  if (!members.length) throw new Error('A group needs at least one LoRA.')
  const names = members.map((member) => member.name)
  if (new Set(names).size !== names.length) throw new Error('A group cannot repeat a LoRA.')
  const existing = loraNames(steps)
  for (const name of names) if (existing.includes(name)) throw new Error(`LoRA "${name}" is already in the tree: remove it first to put it in a group.`)
  const total = members.reduce((sum, member) => sum + member.share, 0) || 1
  const normalized = members.map((member) => ({ name: member.name, share: round2(member.share / total) }))
  return insertAt(steps, { kind: 'group', strength, members: normalized }, position)
}

/** Updates one step at `position` (1-based): its strength, or (group only) new shares in member order, normalized. */
export function setStep(steps: LoraStep[], position: number, change: { strength?: number | null; shares?: number[] }): LoraStep[] {
  const index = position - 1
  if (index < 0 || index >= steps.length) throw new Error(`No LoRA step at position ${position}.`)
  return steps.map((step, i) => {
    if (i !== index) return step
    const strength = change.strength === undefined ? step.strength : change.strength
    if (step.kind === 'base') return { ...step, strength }
    if (!change.shares) return { ...step, strength }
    if (change.shares.length !== step.members.length) throw new Error(`Group at position ${position} has ${step.members.length} members.`)
    const total = change.shares.reduce((sum, share) => sum + share, 0) || 1
    const members = step.members.map((member, memberIndex) => ({ ...member, share: round2(change.shares![memberIndex]! / total) }))
    return { ...step, strength, members }
  })
}

/** Removes a LoRA by name or step position. A group left with one member becomes a base step at the group's strength. */
export function removeLora(steps: LoraStep[], target: { name?: string; position?: number }): LoraStep[] {
  const index = target.position !== undefined ? target.position - 1
    : steps.findIndex((step) => step.kind === 'base' ? step.name === target.name : step.members.some((member) => member.name === target.name))
  if (index < 0 || index >= steps.length) throw new Error('No matching LoRA in the tree.')
  const step = steps[index]!
  if (step.kind === 'base' || target.position !== undefined) return steps.filter((_, i) => i !== index)
  const remaining = step.members.filter((member) => member.name !== target.name)
  if (!remaining.length) return steps.filter((_, i) => i !== index)
  if (remaining.length === 1) return steps.map((item, i) => i === index ? { kind: 'base' as const, name: remaining[0]!.name, strength: step.strength } : item)
  const total = remaining.reduce((sum, member) => sum + member.share, 0) || 1
  return steps.map((item, i) => i === index ? { ...step, members: remaining.map((member) => ({ ...member, share: round2(member.share / total) })) } : item)
}

/** The legacy flat `LoraEntry[]` as a tree: one base step per entry, in order. */
export function stepsFromEntries(entries: readonly LoraEntry[]): LoraStep[] {
  return entries.map((entry) => ({ kind: 'base' as const, name: entry.name, strength: entry.strength }))
}

function isRecord(value: unknown): value is Record<string, unknown> {
  return !!value && typeof value === 'object' && !Array.isArray(value)
}

function isLoraEntry(value: unknown): value is LoraEntry {
  return isRecord(value) && typeof value.name === 'string' && value.name.length > 0 && typeof value.strength === 'number' && Number.isFinite(value.strength)
}

/** The LoRA stack a run's stored parameters used: `loras` when present, else the legacy single `extra_lora`. */
export function lorasOfParameters(parameters: Record<string, unknown>): LoraEntry[] {
  if (Array.isArray(parameters.loras)) return parameters.loras.filter(isLoraEntry)
  const name = parameters.extra_lora
  if (typeof name !== 'string' || !name) return []
  const strength = parameters.extra_lora_strength
  return [{ name, strength: typeof strength === 'number' && Number.isFinite(strength) ? strength : 1 }]
}

/** `parameters` with any legacy `extra_lora`/`extra_lora_strength` turned into `loras` (used wherever stored parameters are replayed into a workflow run). */
export function withLorasParameters<T extends Record<string, unknown>>(parameters: T): Omit<T, 'extra_lora' | 'extra_lora_strength' | 'loras'> & { loras: LoraEntry[] } {
  const { extra_lora: _extraLora, extra_lora_strength: _extraLoraStrength, loras: _loras, ...rest } = parameters as Record<string, unknown>
  return { ...rest, loras: lorasOfParameters(parameters) } as Omit<T, 'extra_lora' | 'extra_lora_strength' | 'loras'> & { loras: LoraEntry[] }
}

/** A stable identity for a stack: names sorted and joined with '+' ('' for none), order-independent like the stack itself. */
export function loraSetKey(loras: readonly { name: string }[]): string {
  return [...loras].map((lora) => lora.name).sort().join('+')
}

/** A blend's two strengths from a ratio (a's share, 0..1) of a total, rounded to 0.01. */
export function blendStrengths(ratio: number, total: number): [number, number] {
  const round = (value: number) => Math.round(value * 100) / 100
  return [round(total * ratio), round(total * (1 - ratio))]
}

/** "LoRA a@0.8 + b@0.4" ('' for none); title or the loader name's file basename. */
export function loraListLabel(loras: readonly { name: string; strength: number; title?: string | null }[]): string {
  if (!loras.length) return ''
  const label = (lora: (typeof loras)[number]) => lora.title ?? lora.name.split('/').pop()!
  return `LoRA ${loras.map((lora) => `${label(lora)}@${lora.strength}`).join(' + ')}`
}
