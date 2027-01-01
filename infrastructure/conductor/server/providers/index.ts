import type { JobLane } from '../../contracts/jobs.ts'
import type { ProviderAuth, ProviderPlugin } from '../../contracts/plugins.ts'
import type { LaneSettings } from '../plugins/lanes.ts'
import type { PluginHost } from '../plugins/host.ts'
import type { ProviderConfig } from '../types.ts'
import { CLOUD_PROVIDERS } from './cloud.ts'
import { ENGINE_PROVIDERS } from './engines.ts'

/**
 * Provider resolution and lane derivation: which provider plugin serves a
 * pushed provider configuration, and the lane (id + settings) its requests
 * run in. Explicit `plugin` wins, then a plugin registered under the
 * provider's own id (xai, anthropic, google), then the configured API shape.
 */

export const BUILTIN_PROVIDERS: ProviderPlugin[] = [...CLOUD_PROVIDERS, ...ENGINE_PROVIDERS]

function relays(plugin: ProviderPlugin | undefined): plugin is ProviderPlugin {
  return !!plugin && plugin.capabilities.dialect !== null
}

export function resolveProviderPlugin(config: ProviderConfig, host: PluginHost): ProviderPlugin {
  const explicit = config.plugin ? host.provider(config.plugin) : undefined
  if (relays(explicit)) return explicit
  const named = host.provider(config.id)
  if (relays(named)) return named
  const byApi = config.api === 'elevenlabs' ? 'elevenlabs'
    : config.api === 'systemone' ? 'systemone'
    : config.api === 'openai-decisions' ? 'openai-decisions'
    : config.api === 'anthropic-messages' ? 'anthropic'
    : config.api === 'google-generative-ai' ? 'google'
    : config.api === 'openai-codex-responses' ? 'openai-codex'
    : config.api === 'openai-responses' ? 'openai-responses'
    : 'openai-compatible'
  const fallback = host.provider(byApi)
  if (!relays(fallback)) throw new Error(`No provider plugin can serve "${config.id}".`)
  return fallback
}

export function providerAuth(config: ProviderConfig, host: PluginHost): ProviderAuth {
  return resolveProviderPlugin(config, host).capabilities.auth
}

export function engineLaneId(lane: JobLane): string {
  return `engine:${lane}`
}

/** Local engines: one at a time, never narrowed. */
export const ENGINE_LANE_SETTINGS: LaneSettings = { capacity: 1, adaptive: false, local: true }

/**
 * The media service runs a few FFmpeg jobs side by side (CPU/NVENC work, no model in VRAM). A constant, not policy: the
 * strict policy parser and its pushed copies are not worth a key until a second knob needs one.
 */
export const MEDIA_LANE_SETTINGS: LaneSettings = { capacity: 2, adaptive: false, local: true }

/** CPU-only engine jobs (Blender, quad remeshing) run side by side while the cards work, as the research plans for 192 GB of RAM. */
export const ENGINE_CPU_LANE_SETTINGS: LaneSettings = { capacity: 4, adaptive: false, local: true }

/**
 * The Blender service runs a pool of headless Blender workers (CPU, one job each, independent of every GPU lane). The lane's
 * capacity is the pool size by the service's own rule: `BLENDER_WORKERS`, else max(1, cpu_count // 8). Set the variable for both
 * Conductor and the Blender container or neither.
 */
export function blenderLaneCapacity(): number {
  const set = Number(process.env.BLENDER_WORKERS)
  if (Number.isInteger(set) && set >= 1) return Math.min(64, set)
  return Math.max(1, Math.floor(navigator.hardwareConcurrency / 8) || 1)
}
export const BLENDER_LANE_SETTINGS: LaneSettings = { capacity: blenderLaneCapacity(), adaptive: false, local: true }

/** The anatomy worker: CPU, one job at a time (its ops use every core), independent of every GPU lane. */
export const ANATOMY_LANE_SETTINGS: LaneSettings = { capacity: 1, adaptive: false, local: true }

export function engineLaneSettings(lane: JobLane): LaneSettings {
  if (lane === 'media') return MEDIA_LANE_SETTINGS
  if (lane === 'engine') return ENGINE_CPU_LANE_SETTINGS
  if (lane === 'blender') return BLENDER_LANE_SETTINGS
  if (lane === 'anatomy') return ANATOMY_LANE_SETTINGS
  return ENGINE_LANE_SETTINGS
}

export function laneIdFor(config: ProviderConfig, plugin: ProviderPlugin): string {
  return plugin.capabilities.jobLane ? engineLaneId(plugin.capabilities.jobLane) : `provider:${config.id}`
}

export function deriveLaneSettings(config: ProviderConfig, plugin: ProviderPlugin): LaneSettings {
  if (plugin.capabilities.local) return plugin.capabilities.jobLane ? engineLaneSettings(plugin.capabilities.jobLane) : ENGINE_LANE_SETTINGS
  const capacity = config.parallel ? config.maxParallel : 1
  // a server with fixed slots is never narrowed by latency; one that keeps one model loaded runs one model at a time;
  // a gateway with per-model concurrency enforces each model's own slot limit from live metadata
  return {
    capacity,
    adaptive: capacity > 1 && !plugin.capabilities.fixedSlots && !plugin.capabilities.modelConcurrency,
    local: false,
    ...(plugin.capabilities.oneModel ? { oneModel: true } : {}),
    ...(plugin.capabilities.modelConcurrency ? { modelConcurrency: true } : {}),
  }
}
