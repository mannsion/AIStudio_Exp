import type { SoundEngine } from '~/lib/engines/types'
import { modelsGate } from '~/server/models-gate/gate'
import { weightroom, type WeightroomClient } from '~/server/weightroom/client'
import type { InstalledSoundModel, SoundEngineStatus } from '../contracts/types'

/**
 * Discovers installed sound models directly from Weightroom:
 * - Official pinned checkpoints from `models/comfyui.json` stages (`qwen3-tts-1.7b-design`, etc.)
 * - Community fine-tunes / custom checkpoints downloaded from Hugging Face into Weightroom under `tts` (`qwen3-tts` lineage)
 *   or `audio-encoder` (`qwen3-tts-tokenizer`).
 * Every loader path returned is relative to Weightroom's `views/comfyui` root (mounted at `/models` in engine containers).
 */

function inferRole(family: string | null, kind: string, name: string, viewPath: string): InstalledSoundModel['role'] {
  const hay = `${family ?? ''} ${name} ${viewPath}`.toLowerCase()
  if (kind === 'audio-encoder' || family === 'qwen3-tts-tokenizer' || hay.includes('tokenizer')) return 'tokenizer'
  if (family === 'qwen3-tts-design' || hay.includes('voicedesign') || hay.includes('voice-design') || hay.includes('design')) return 'design'
  if (family === 'qwen3-tts-custom' || hay.includes('customvoice') || hay.includes('custom-voice') || hay.includes('custom')) return 'custom'
  if (family === 'qwen3-tts-base' || /\bbase\b/.test(hay) || hay.includes('-base')) return 'base'
  return 'any'
}

function inferVariantHint(name: string, viewPath: string): '1.7b' | '0.6b' | null {
  const hay = `${name} ${viewPath}`.toLowerCase()
  if (hay.includes('1.7b') || hay.includes('1_7b')) return '1.7b'
  if (hay.includes('0.6b') || hay.includes('0_6b')) return '0.6b'
  return null
}

function officialModelPaths(engine: SoundEngine): Set<string> {
  const paths = new Set<string>()
  for (const variant of engine.variants) {
    for (const viewPath of Object.values(variant.defaultModels)) {
      if (viewPath) paths.add(viewPath.replace(/^\/+/, ''))
    }
  }
  return paths
}

export type SoundModelDiscoveryDeps = {
  weightroom: Pick<WeightroomClient, 'models' | 'reportUsage'>
  stageCheck: (stage: string) => Promise<{ present: boolean; title: string }>
}

const defaultDeps = (): SoundModelDiscoveryDeps => ({
  weightroom: weightroom(),
  stageCheck: async (stage) => {
    const items = await modelsGate().stage(stage, false)
    const first = items[0]
    return {
      present: items.length > 0 && items.every((item) => item.state === 'present'),
      title: first?.title ?? stage,
    }
  },
})

export async function inspectSoundEngineModels(
  engine: SoundEngine,
  deps: SoundModelDiscoveryDeps = defaultDeps(),
): Promise<SoundEngineStatus> {
  const official = officialModelPaths(engine)
  const installedByPath = new Map<string, InstalledSoundModel>()

  try {
    const queries = await Promise.all([
      deps.weightroom.models({ target: engine.target, view: 'comfyui', limit: 100 }).catch(() => ({ items: [] })),
      deps.weightroom.models({ kind: 'tts', family: 'qwen3-tts', lineage: true, view: 'comfyui', limit: 100 }).catch(() => ({ items: [] })),
      deps.weightroom.models({ kind: 'audio-encoder', family: 'qwen3-tts-tokenizer', lineage: true, view: 'comfyui', limit: 20 }).catch(() => ({ items: [] })),
    ])
    for (const page of queries) {
      for (const record of page.items) {
        const link = record.links.find((item) => item.view === 'comfyui')
        if (!link) continue
        const viewPath = `${link.folder}/${link.name}`.replace(/^\/+/, '')
        if (installedByPath.has(viewPath)) continue
        const family = record.family ?? null
        const kind = record.kind
        const sizeBytes = record.size ?? 0
        const sourceRepo = record.source === 'hf' ? record.sourceRef.replace(/^hf:/, '').split('@')[0] : undefined
        installedByPath.set(viewPath, {
          id: record.id,
          name: record.name,
          family,
          kind,
          viewPath,
          sizeBytes,
          sourceRepo,
          official: official.has(viewPath),
          role: inferRole(family, kind, record.name, viewPath),
          variantHint: inferVariantHint(record.name, viewPath),
        })
      }
    }
  } catch {
    // Weightroom offline or unreachable: return empty list without crashing Sound UI
  }

  const stageMap = new Map<string, { viewPath: string; fallbackTitle: string }>()
  for (const variant of engine.variants) {
    for (const [role, stage] of Object.entries(variant.stages)) {
      if (!stage || stageMap.has(stage)) continue
      const viewPath = (variant.defaultModels as Record<string, string | undefined>)[role] ?? ''
      stageMap.set(stage, { viewPath, fallbackTitle: `${engine.label} ${variant.short} ${role}` })
    }
  }

  const stages: SoundEngineStatus['stages'] = {}
  await Promise.all([...stageMap.entries()].map(async ([stage, info]) => {
    try {
      const checked = await deps.stageCheck(stage)
      stages[stage] = {
        present: checked.present || installedByPath.has(info.viewPath),
        title: checked.title || info.fallbackTitle,
        viewPath: info.viewPath,
      }
    } catch {
      stages[stage] = {
        present: installedByPath.has(info.viewPath),
        title: info.fallbackTitle,
        viewPath: info.viewPath,
      }
    }
  }))

  const installed = [...installedByPath.values()].sort((a, b) => {
    if (a.official !== b.official) return a.official ? -1 : 1
    return a.name.localeCompare(b.name)
  })

  return { engineId: engine.id, installed, stages }
}

/** Fire-and-forget usage tracking in Weightroom Storage whenever Sound runs a model folder. */
export function reportSoundModelUse(
  viewPaths: readonly string[],
  client: Pick<WeightroomClient, 'reportUsage'> = weightroom(),
): void {
  const names = [...new Set(viewPaths.map((p) => p.replace(/^\/+/, '').split('/').slice(1).join('/') || p).filter(Boolean))]
  if (!names.length) return
  void client.reportUsage(names).catch(() => {})
}
