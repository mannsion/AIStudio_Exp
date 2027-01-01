import type { AgentDocs } from '~/lib/agent-docs/docs'
import type { SoundEngine } from '~/lib/engines/types'
import type { InstalledSoundModel, SoundVoice } from '../contracts/types'

/**
 * Renders the active sound engine's editable agent doc (`engines/qwen3-tts.md`) together with live facts
 * from the engine declaration and Weightroom's installed models, so Bit always sees exact speakers,
 * languages, variant matrices, installed community fine-tunes, and editable rules.
 */
function parseListSection(raw: string): string[] {
  const items: string[] = []
  for (const line of raw.split('\n')) {
    const trimmed = line.trim()
    if (!trimmed) continue
    if (trimmed.startsWith('- ') || trimmed.startsWith('* ')) {
      items.push(trimmed.slice(2).trim())
    } else if (/^\d+\.\s+/.test(trimmed)) {
      items.push(trimmed.replace(/^\d+\.\s+/, '').trim())
    } else if (items.length > 0) {
      items[items.length - 1] = `${items[items.length - 1]} ${trimmed}`
    } else {
      items.push(trimmed)
    }
  }
  return items.filter(Boolean)
}

export function renderSoundEngineGuide(
  engine: SoundEngine,
  docs: Pick<AgentDocs, 'text'>,
  installed: readonly InstalledSoundModel[] = [],
): string {
  const docId = `engines/${engine.id}`
  const description = docs.text(docId, 'Description')
  const hint = docs.text(docId, 'Settings hint')
  const promptRules = parseListSection(docs.text(docId, 'Prompting rules'))
  const performance = docs.text(docId, 'Performance & paralinguistics')
  const designRules = parseListSection(docs.text(docId, 'Voice design rules'))
  const cloneRules = parseListSection(docs.text(docId, 'Cloning rules'))
  const emotionalArcs = docs.text(docId, 'Emotional arcs & mixing')
  const direction = docs.text(docId, 'Direction notes')

  const lines: string[] = [`### ${engine.label} (${engine.id})`]
  if (description) lines.push(description)
  lines.push('', '**Variants:**')
  for (const variant of engine.variants) {
    lines.push(`- \`${variant.id}\` (${variant.label}, ~${variant.vramGb} GB VRAM): modes [${variant.modes.join(', ')}] · instruction control: ${variant.instruct ? 'yes' : 'NO (use 1.7b for instruct or VoiceDesign)'}. ${variant.description}`)
  }
  lines.push('', `**Languages:** ${engine.languages.join(', ')}`)
  if (engine.speakers.length) {
    lines.push('', '**Built-in CustomVoice speakers:**')
    for (const s of engine.speakers) {
      lines.push(`- \`${s.id}\` (${s.gender}, ${s.nativeLanguage}${s.dialect ? ` · ${s.dialect}` : ''}): ${s.description}`)
    }
  }
  if (installed.length) {
    lines.push('', '**Installed Weightroom checkpoints (available immediately without download):**')
    for (const model of installed) {
      lines.push(`- \`${model.viewPath}\` (${model.name} · role: ${model.role}${model.variantHint ? ` · ${model.variantHint}` : ''}${model.official ? '' : ' · community/fine-tune'})`)
    }
  }
  if (hint) lines.push('', `**Settings & sampling:** ${hint}`)
  if (promptRules.length) lines.push('', '**Prompting & script rules:**', ...promptRules.map((item) => `- ${item}`))
  if (performance) lines.push('', '**Performance & paralinguistics mastery:**', performance)
  if (designRules.length) lines.push('', '**Voice design rules:**', ...designRules.map((item) => `- ${item}`))
  if (cloneRules.length) lines.push('', '**Voice cloning & emotional cloning rules:**', ...cloneRules.map((item) => `- ${item}`))
  if (emotionalArcs) lines.push('', '**Emotional arcs, beat-splitting & mixing:**', emotionalArcs)
  if (direction) lines.push('', '**Direction notes:**', direction)
  return lines.join('\n')
}

export function formatVoiceBankForState(voices: readonly SoundVoice[]): string {
  if (!voices.length) return 'None saved yet. Use design_voice(..., save_voice=...) or save_voice to build a reusable cast.'
  return voices.map((v) => {
    const excerpt = v.refText.length > 90 ? `${v.refText.slice(0, 87)}…` : v.refText
    return `- "${v.name}" (id: ${v.id}) · ${v.origin} · ${v.language} · ${v.metrics.seconds.toFixed(1)}s · ${v.description || v.designInstruct || 'no description'}${excerpt ? ` · transcript: "${excerpt}"` : ' · (no transcript: x-vector clone only)'}`
  }).join('\n')
}
