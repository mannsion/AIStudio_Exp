import { readFile } from 'node:fs/promises'
import { join } from 'node:path'
import { parseManifest } from '../../../../../infrastructure/weightroom/packages/cli/manifest'
import type { GateGroup } from '../../lib/models-gate/types'
import type { EnsureItem } from '../weightroom/client'
import { findRepositoryPath } from '../workspace-root'

/**
 * What the app needs from weightroom, read from the services' own manifests (weightroom's manifest
 * format, converted by weightroom's own `parseManifest`):
 *   infrastructure/configuration/models/comfyui.json  `stages.image` and the stages the video and vision engines name;
 *     items with `convert` are made by a script, not downloaded, so skipped;
 *     an image engine's support stage (its `support`, else its VAE role's `standardStage`: VAE and text encoders) while any of that
 *     engine's models is installed (src/server/models-gate/gate.ts)
 */
export type ManifestItem = {
  title?: string
  ref?: string
  as: string
  files?: string[]
  exclude?: string[]
  folder?: boolean
  sha256?: string
  unsafe?: boolean
  convert?: unknown
}

/** One required model: how weightroom ensures it. */
export type Requirement = { key: string; group: GateGroup; title: string; model: string; ensure: EnsureItem; hashes?: Record<string, string> }

export type GatePaths = {
  /** the repository root (where `docker compose` runs) */
  root: string
  comfyModels: string
}

export function repositoryGatePaths(): GatePaths {
  const infrastructure = findRepositoryPath('infrastructure')
  if (!infrastructure) throw new Error('Cannot find the repository\'s infrastructure folder above the app.')
  return {
    root: join(infrastructure, '..'),
    comfyModels: join(infrastructure, 'configuration', 'models', 'comfyui.json'),
  }
}

export function requirementKey(item: EnsureItem): string {
  return `${item.link.view}:${item.link.folder}/${item.link.name}`
}

export async function readJson(path: string): Promise<unknown> {
  const text = await readFile(path, 'utf8')
  try {
    return JSON.parse(text.replace(/^﻿/, ''))
  } catch (error) {
    throw new Error(`${path}: ${error instanceof Error ? error.message : 'invalid JSON'}`)
  }
}

function toRequirement(group: GateGroup, view: 'comfyui', item: ManifestItem): Requirement {
  const [ensure] = parseManifest({ view, models: [item] })
  return { key: requirementKey(ensure), group, title: item.title?.trim() || ensure.link.name, model: item.as, ensure }
}

/** One stage of ComfyUI's manifest (downloadable items only). */
export async function comfyStageRequirements(paths: GatePaths, stage: string, group: GateGroup): Promise<Requirement[]> {
  const manifest = await readJson(paths.comfyModels) as { stages?: Record<string, ManifestItem[]> }
  const items = manifest?.stages?.[stage]
  if (!Array.isArray(items)) throw new Error(`${paths.comfyModels}: stages.${stage} is missing.`)
  return items.filter((item) => !(item && typeof item === 'object' && 'convert' in item)).map((item) => toRequirement(group, 'comfyui', item))
}
