import { familyFromHf } from '../../core/mod.ts'
import type { Claim } from '../../core/mod.ts'
import type { HfCardData } from './wire.ts'

export type ParsedCard = {
  /** the raw README.md text, YAML front matter included — this is what's stored as the card */
  markdown: string
  attrs: HfCardData | null
  claims: Claim[]
  family: string | null
}

const FRONT_MATTER = /^(?:---\r?\n)([\s\S]*?)\r?\n(?:---|\.\.\.)(?:\r?\n|$)/

/** Parses a model card's `README.md`, keeping the front matter in the stored markdown (design.md §6)
 *  while also reading it for classification claims (`base_model`, `tags`, …) via `familyFromHf`. */
export function parseHfCard(readme: string): ParsedCard {
  const match = FRONT_MATTER.exec(readme)
  if (!match) return { markdown: readme, attrs: null, claims: [], family: null }
  let attrs: HfCardData | null = null
  try {
    const parsed = Bun.YAML.parse(match[1])
    attrs = parsed && typeof parsed === 'object' ? (parsed as HfCardData) : null
  } catch {
    return { markdown: readme, attrs: null, claims: [], family: null }
  }
  const { family, claims } = familyFromHf({
    baseModel: attrs?.base_model,
    tags: attrs?.tags,
    pipelineTag: attrs?.pipeline_tag,
    libraryName: attrs?.library_name,
  })
  return { markdown: readme, attrs, claims, family }
}

const MARKDOWN_IMAGE = /!\[[^\]]*\]\(([^)\s]+)(?:\s+"[^"]*")?\)/g
const HTML_IMAGE_SRC = /<img[^>]+src=["']([^"']+)["']/gi

/** Absolute image URLs found in the card markdown; a relative path is resolved against the commit. */
export function extractCardImageUrls(markdown: string, repo: string, commit: string): string[] {
  const found = new Set<string>()
  for (const match of markdown.matchAll(MARKDOWN_IMAGE)) found.add(match[1])
  for (const match of markdown.matchAll(HTML_IMAGE_SRC)) found.add(match[1])
  const urls: string[] = []
  for (const raw of found) {
    if (raw.startsWith('data:')) continue
    try {
      urls.push(new URL(raw).toString())
    } catch {
      const cleaned = raw.replace(/^\.?\//, '')
      urls.push(`https://huggingface.co/${repo}/resolve/${commit}/${cleaned}`)
    }
  }
  return urls
}
