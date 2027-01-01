/**
 * Evidence from a library-relative path (docs/compatibility.md §4, `path:…` claims).
 *
 * Kind (and the `diffusers` format signal) come only from the **top** folder segment — an
 * unrecognized top folder gives no kind claim at all (`mvadapter/`, `skintokens/`, `unirig/`,
 * `ultrashape/`, … are real custom-node folders under `/data/aimodels` that weightroom does not
 * classify by path; imports still keep their exact relative path, just with kind `other`). Family
 * hints are checked against every directory segment (weight 0.6) and the file name (weight 0.3),
 * so `checkpoints/sdxl/illustrious/x.safetensors` and a bare `loras/qwen-image-2.1-consistency
 * .safetensors` (no family subfolder — a real file in the user's library) both carry evidence.
 */

import type { Claim } from './types.ts'
import { kindFromComfyFolder, kindFromFileName } from './kinds.ts'
import { FAMILIES } from './families.ts'

function stripExtension(fileName: string): string {
  const i = fileName.lastIndexOf('.')
  return i <= 0 ? fileName : fileName.slice(0, i)
}

/** The hint appears in the text and is not the start of a longer name ('qwen_image_2' is not in 'qwen_image_2.1', 'qwen3' not in 'qwen3vl'). */
function hintIn(text: string, hint: string): boolean {
  for (let at = text.indexOf(hint); at !== -1; at = text.indexOf(hint, at + 1)) {
    const next = text.slice(at + hint.length, at + hint.length + 2)
    if (next === '' || !(/^[a-z0-9]/.test(next) || /^\.[0-9]/.test(next))) return true
  }
  return false
}

/**
 * Per family, the longer hints of other families that declare they shadow it (`pathHintsShadow`): `minimax_h3_image` (MiniMax
 * H3 Image, an image model) begins with H3's `minimax_h3`, and is not an H3 file.
 */
const SHADOWING_HINTS = new Map<string, string[]>(FAMILIES.map((family) => [
  family.id,
  FAMILIES.filter((other) => other.aliases.pathHintsShadow?.includes(family.id)).flatMap((other) => other.aliases.pathHints ?? []),
]))

/** The text with every shadowing hint blanked out, so a shorter hint is only found outside them. */
function withoutShadows(text: string, familyId: string): string {
  let result = text
  for (const hint of SHADOWING_HINTS.get(familyId) ?? []) {
    if (hintIn(result, hint)) result = result.split(hint).join(' '.repeat(hint.length))
  }
  return result
}

export function claimsFromPath(relativePath: string): Claim[] {
  const claims: Claim[] = []
  const normalized = relativePath.replace(/\\/g, '/').replace(/^\/+/, '')
  const segments = normalized.split('/').filter((s) => s.length > 0)
  if (segments.length === 0) return claims

  const fileName = segments[segments.length - 1]
  const dirSegments = segments.slice(0, -1)

  // --- kind from the file name itself: a prefix that names a kind (`mmproj-…`), wherever it sits ---
  const namedKind = kindFromFileName(fileName)
  if (namedKind) claims.push({ attr: 'kind', value: namedKind, from: `path:${fileName}`, weight: 0.9 })

  // --- kind / format: the top folder only ---
  if (dirSegments.length > 0) {
    const top = dirSegments[0]
    const topLower = top.toLowerCase()
    if (topLower === 'diffusers') {
      claims.push({ attr: 'format', value: 'diffusers', from: `path:${top}`, weight: 0.6 })
    } else {
      const kind = kindFromComfyFolder(topLower)
      if (kind) claims.push({ attr: 'kind', value: kind, from: `path:${top}`, weight: 0.6 })
    }
  }

  // --- family: every directory segment, then the file name ---
  const fileLower = stripExtension(fileName).toLowerCase()
  const dirLowers = dirSegments.map((s) => s.toLowerCase())

  for (const family of FAMILIES) {
    const hints = family.aliases.pathHints ?? []
    if (hints.length === 0) continue

    let bestWeight = 0
    let bestFrom = ''
    for (const dirLower of dirLowers) {
      const dirText = withoutShadows(dirLower, family.id)
      for (const hint of hints) {
        if (dirText === hint || hintIn(dirText, hint)) {
          if (0.6 > bestWeight) {
            bestWeight = 0.6
            bestFrom = `path:${dirLower}`
          }
        }
      }
    }
    if (bestWeight === 0) {
      const fileText = withoutShadows(fileLower, family.id)
      for (const hint of hints) {
        if (hintIn(fileText, hint)) {
          bestWeight = 0.3
          bestFrom = `path:${fileName}`
          break
        }
      }
    }
    if (bestWeight > 0) {
      claims.push({ attr: 'family', value: family.id, from: bestFrom, weight: bestWeight })
    }
  }

  return claims
}
