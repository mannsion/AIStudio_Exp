/**
 * Recommended generation sizes (docs/compatibility.md §8). The table (`sizes.json`) is research
 * data: every number is quoted from an official source, checked in with the record. This module
 * is the only code that reads it — pure, no I/O, browser-safe, no family-specific branches.
 *
 * Resolution order for one model (first match wins): override (the user's own setting) → card (a
 * size stated in the model's own source text) → assistant (the evidence-checked profile, only when a quote is the author's
 * words naming the size: `authorSizeEvidence`) → metadata (the file header, only when it is not smaller in area than the
 * base-model/family table's native size) → base-model (the source's own `baseModel`/`base_model` string) → family
 * (walking the lineage). `sizesFor` implements that order; `statedSizes` is the conservative text parser behind "card".
 */

import table from './sizes.json' with { type: 'json' }
import type { Claim } from './types.ts'
import type { Evidence } from './profile.ts'
import { familyLineage, getFamily } from './families.ts'

export type SizePair = [width: number, height: number]
export type SizeBounds = { min?: number; max?: number }
export type SizeEntry = {
  native: SizePair
  sizes?: SizePair[]
  multipleOf?: number
  edge?: SizeBounds
  megapixels?: SizeBounds
  note?: string
  sources: { url: string; quote: string }[]
}

/** The research table, typed (`sizes.json`; do not change its numbers, sources or quotes by hand). */
export const SIZES = table as unknown as {
  families: Record<string, SizeEntry>
  baseModels: Record<string, SizeEntry>
  none: Record<string, string>
  checked: string
}

/** What Weightroom recommends for one model (ModelView.sizes). 1 MP = 1024 × 1024 pixels. */
export type ModelSizes = {
  native: SizePair // the default size; also sizes[0]
  sizes: SizePair[] // recommended sizes, width first, native first
  multipleOf: number | null
  edge: SizeBounds | null
  megapixels: SizeBounds | null
  from: 'override' | 'card' | 'assistant' | 'metadata' | 'base-model' | 'family'
  basis: string // plain words: "Set on this model", "Model card", "Model assistant", "File metadata", "SDXL Turbo (official)", "Qwen-Image 2.1 family", "Flux.1 family (Chroma's parent)"
  note?: string
  sources: { label: string; url?: string; quote?: string }[]
}

/** `entry.sizes` when the entry gives a list, else just its `native` size. */
export function entrySizes(entry: SizeEntry): SizePair[] {
  return entry.sizes ?? [entry.native]
}

const SIZE_KEYWORD = /\b(resolutions?|sizes?|dimensions?|aspect|bucket|width|height|recommended|px)\b/i
const PAIR_PATTERN = /(\d{3,4})\s*[x×*]\s*(\d{3,4})/g
const SQUARE_PX_PATTERN = /(\d{3,4})\s?px/g
const ENTITIES: Record<string, string> = { '&amp;': '&', '&lt;': '<', '&gt;': '>', '&quot;': '"', '&#39;': "'", '&nbsp;': ' ', '&times;': 'x' }

function decodeEntities(text: string): string {
  return text.replace(/&amp;|&lt;|&gt;|&quot;|&#39;|&nbsp;|&times;/g, (entity) => ENTITIES[entity] ?? entity)
}

function stripTags(text: string): string {
  return text.replace(/<[^>]*>/g, ' ')
}

function inValidRange(side: number): boolean {
  return side >= 256 && side <= 4096 && side % 8 === 0
}

/** Is the character at `index` (or absent) part of a URL/filename token, so a digit pair there is not a size? */
function touchesUrlOrFilename(line: string, start: number, end: number): boolean {
  const before = start > 0 ? line[start - 1] : ''
  const after = end < line.length ? line[end] : ''
  const edgeChars = /[/._=\-A-Za-z]/
  if (edgeChars.test(before) || edgeChars.test(after)) return true
  const prefix = line.slice(0, start)
  const lastHttp = prefix.lastIndexOf('http://') >= 0 || prefix.lastIndexOf('https://') >= 0
  if (lastHttp) {
    // only disqualify when no whitespace separates the URL token from this match
    const tail = prefix.slice(Math.max(prefix.lastIndexOf('http://'), prefix.lastIndexOf('https://')))
    if (!/\s/.test(tail)) return true
  }
  return false
}

/**
 * A conservative parser for sizes stated in a model's own source text (card/version notes/README).
 * Only lines with a size-related keyword qualify; pairs touching a URL, file name or extra letters
 * are skipped; both sides must be in 256..4096 and divisible by 8. Returns `null` when nothing
 * qualifies.
 */
export function statedSizes(text: string): { sizes: SizePair[]; quote: string } | null {
  const plain = decodeEntities(stripTags(text))
  const lines = plain.split(/\r?\n/).flatMap((line) => line.split(/(?<=[.!?])\s+/))
  for (const rawLine of lines) {
    const line = rawLine.trim()
    if (!line || !SIZE_KEYWORD.test(line)) continue

    const pairs: SizePair[] = []
    for (const match of line.matchAll(PAIR_PATTERN)) {
      const start = match.index ?? 0
      const end = start + match[0].length
      if (touchesUrlOrFilename(line, start, end)) continue
      const w = Number(match[1])
      const h = Number(match[2])
      if (inValidRange(w) && inValidRange(h)) pairs.push([w, h])
    }

    if (/resolution/i.test(line)) {
      for (const match of line.matchAll(SQUARE_PX_PATTERN)) {
        const start = match.index ?? 0
        const end = start + match[0].length
        if (touchesUrlOrFilename(line, start, end)) continue
        const side = Number(match[1])
        if (inValidRange(side)) pairs.push([side, side])
      }
    }

    if (pairs.length === 0) continue
    const unique: SizePair[] = []
    const seen = new Set<string>()
    for (const pair of pairs) {
      const key = `${pair[0]}x${pair[1]}`
      if (seen.has(key)) continue
      seen.add(key)
      unique.push(pair)
    }
    return { sizes: unique, quote: line.length > 240 ? `${line.slice(0, 240)}` : line }
  }
  return null
}

/** Image or generation metadata (an example's JSON fields, an A1111 parameter line): its numbers describe one picture, not the model. */
const IMAGE_METADATA = /"(?:width|height|size|seed|steps|sampler|cfgScale)"\s*:|\b(?:width|height)\s*[:=]\s*\d|\bSize\s*:\s*\d|\bSeed\s*:\s*\d|\bModel hash\s*:/i

/**
 * The evidence items that are an author's words about the size `native`: the quote names it as prose ("1024x1024",
 * "1216 × 832", "1024 by 1024", "1024px" for a square) and is not image metadata. The dimensions of an example image
 * (`"width":864,"height":1536`, `Size: 864x1536`) are never evidence of a model's size.
 */
export function authorSizeEvidence(native: SizePair, evidence: Evidence[]): Evidence[] {
  const [w, h] = native
  const pair = new RegExp(`(?<!\\d|\\d\\.)${w}\\s*(?:[x×*]|by)\\s*${h}(?!\\d|\\.\\d)`, 'i')
  const square = w === h ? new RegExp(`(?<!\\d|\\d\\.)${w}\\s?px\\b`, 'i') : null
  return evidence.filter(({ quote }) => !IMAGE_METADATA.test(quote) && (pair.test(quote) || (square?.test(quote) ?? false)))
}

function area([w, h]: SizePair): number {
  return w * h
}

function sourcesOf(entry: SizeEntry): { label: string; url?: string; quote?: string }[] {
  return entry.sources.map((source) => {
    let label = source.url
    try {
      label = new URL(source.url).hostname
    } catch {
      // keep the raw url as the label
    }
    return { label, url: source.url, quote: source.quote }
  })
}

function constraintsOf(entry: SizeEntry | undefined): Pick<ModelSizes, 'multipleOf' | 'edge' | 'megapixels'> {
  return { multipleOf: entry?.multipleOf ?? null, edge: entry?.edge ?? null, megapixels: entry?.megapixels ?? null }
}

/** Looks up `baseModels` (Civitai strings or HF repos, tried exactly as given) against `SIZES.baseModels`. */
function findBaseModelEntry(baseModels: string[]): { label: string; entry: SizeEntry } | null {
  for (const label of baseModels) {
    const entry = SIZES.baseModels[label]
    if (entry) return { label, entry }
  }
  return null
}

/** Walks `familyLineage(family)` (self first, then ancestors) against `SIZES.families`. */
function findFamilyEntry(family: string): { familyId: string; entry: SizeEntry } | null {
  for (const id of familyLineage(family)) {
    const entry = SIZES.families[id]
    if (entry) return { familyId: id, entry }
  }
  return null
}

function highestWeightSizeClaim(claims: Claim[]): Claim | null {
  let best: Claim | null = null
  for (const claim of claims) {
    if (claim.attr !== 'size') continue
    if (!best || claim.weight > best.weight) best = claim
  }
  return best
}

function parseWxH(value: string): SizePair | null {
  const match = value.match(/^(\d{3,4})x(\d{3,4})$/i)
  if (!match) return null
  return [Number(match[1]), Number(match[2])]
}

/** Moves the first square pair to the front, else leaves order as given; falls back to the first pair. */
function withNativeFirst(sizes: SizePair[]): { native: SizePair; sizes: SizePair[] } {
  const squareIndex = sizes.findIndex(([w, h]) => w === h)
  if (squareIndex <= 0) return { native: sizes[0], sizes }
  const reordered = [sizes[squareIndex], ...sizes.slice(0, squareIndex), ...sizes.slice(squareIndex + 1)]
  return { native: reordered[0], sizes: reordered }
}

export type SizesForInput = {
  override?: { native: SizePair; sizes?: SizePair[] } | null
  stated?: { sizes: SizePair[]; quote: string; label: string; url?: string } | null
  /** the assistant's `profile.sizes`; used only when `authorSizeEvidence` keeps one of its quotes (older profiles may hold image dimensions) */
  assistant?: { native: SizePair; sizes: SizePair[]; evidence: Evidence[] } | null
  claims: Claim[]
  baseModels: string[]
  family: string | null
}

/**
 * Resolves one model's sizes, first match wins:
 * 1. override: the size set on this model, whatever it is;
 * 2. card: a size stated in the model's own source text (`statedSizes`);
 * 3. assistant: the learned profile's size, only when one of its quotes is the author's words naming it
 *    (`authorSizeEvidence`); a size grounded only in an example image's dimensions is ignored;
 * 4. metadata: the file header's size claim, skipped when its area is smaller than the base-model/family table's native
 *    size (a training resolution in a header never shrinks a family that draws larger);
 * 5. base-model: the table entry for the source's own base-model string (official research data, may be smaller);
 * 6. family: the table entry for the family or its nearest ancestor.
 * Below an author's statement, nothing weaker than the table replaces a family's native size with a smaller area; the
 * base-model entry is table data for that exact base and may (SDXL Turbo is 512x512 in the SDXL family).
 */
export function sizesFor(input: SizesForInput): ModelSizes | null {
  const baseModelMatch = findBaseModelEntry(input.baseModels)
  const familyMatch = input.family ? findFamilyEntry(input.family) : null
  const constraints = constraintsOf(baseModelMatch?.entry ?? familyMatch?.entry)

  if (input.override) {
    // the size the user set leads, whatever its shape
    const { native } = input.override
    const sizes = [native, ...(input.override.sizes ?? []).filter(([w, h]) => w !== native[0] || h !== native[1])]
    return { native, sizes, ...constraints, from: 'override', basis: 'Set on this model', sources: [{ label: 'Set on this model' }] }
  }

  if (input.stated) {
    const { native, sizes } = withNativeFirst(input.stated.sizes)
    return {
      native, sizes, ...constraints, from: 'card', basis: 'Model card',
      sources: [{ label: input.stated.label, url: input.stated.url, quote: input.stated.quote }],
    }
  }

  const authorEvidence = input.assistant ? authorSizeEvidence(input.assistant.native, input.assistant.evidence) : []
  if (input.assistant && authorEvidence.length > 0) {
    const { native, sizes } = input.assistant
    return {
      native, sizes: [native, ...sizes.filter(([w, h]) => w !== native[0] || h !== native[1])], ...constraints, from: 'assistant', basis: 'Model assistant',
      sources: authorEvidence.map((item) => ({ label: new URL(item.url, 'https://invalid.invalid').hostname, url: item.url, quote: item.quote })),
    }
  }

  const metadataClaim = highestWeightSizeClaim(input.claims)
  const metadataPair = metadataClaim ? parseWxH(metadataClaim.value) : null
  const tableNative = (baseModelMatch?.entry ?? familyMatch?.entry)?.native
  if (metadataClaim && metadataPair && (!tableNative || area(metadataPair) >= area(tableNative))) {
    const { native, sizes } = withNativeFirst([metadataPair])
    return { native, sizes, ...constraints, from: 'metadata', basis: 'File metadata', sources: [{ label: metadataClaim.from }] }
  }

  // a table entry's own `native` leads (data tests keep it first in `sizes`); it need not be square (video, SVD)
  if (baseModelMatch) {
    const { native } = baseModelMatch.entry
    return {
      native, sizes: entrySizes(baseModelMatch.entry), ...constraints, from: 'base-model', basis: baseModelMatch.label,
      ...(baseModelMatch.entry.note ? { note: baseModelMatch.entry.note } : {}),
      sources: sourcesOf(baseModelMatch.entry),
    }
  }

  if (familyMatch) {
    const { native } = familyMatch.entry
    const sizes = entrySizes(familyMatch.entry)
    const matchedFamily = getFamily(familyMatch.familyId)
    const requestedFamily = input.family ? getFamily(input.family) : undefined
    const basis = familyMatch.familyId === input.family
      ? `${matchedFamily?.label ?? familyMatch.familyId} family`
      : `${matchedFamily?.label ?? familyMatch.familyId} family (${requestedFamily?.label ?? input.family}'s parent)`
    return {
      native, sizes, ...constraints, from: 'family', basis,
      ...(familyMatch.entry.note ? { note: familyMatch.entry.note } : {}),
      sources: sourcesOf(familyMatch.entry),
    }
  }

  return null
}
