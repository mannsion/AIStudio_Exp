import { readFile } from 'node:fs/promises'
import type { CpuInventory } from '../../../contracts/setup-status.ts'

/** Optional sysfs-style topology (logical CPUs per physical core is unknown from cpuinfo alone on some kernels). */
export type CpuTopology = { physical?: number }

const NOT_CAPABLE = 'This CPU has no AVX2/FMA: the vision service cannot run on it.'

/** Read a Linux /proc/cpuinfo text into what the vision service needs to know; pure so it can be tested. */
export function parseCpuInventory(cpuinfo: string, topology: CpuTopology = {}): CpuInventory {
  const blocks = cpuinfo.split(/\r?\n\s*\r?\n/).map((block) => block.trim()).filter(Boolean)
  const processors = blocks.filter((block) => /^processor\s*:/m.test(block))
  const field = (block: string, name: string) => block.match(new RegExp(`^${name}\\s*:\\s*(.*)$`, 'm'))?.[1]?.trim() ?? null
  const first = processors[0] ?? ''
  const flags = new Set((field(first, 'flags') ?? '').split(/\s+/).filter(Boolean))
  const logical = processors.length
  const cores = new Set<string>()
  for (const block of processors) {
    const pkg = field(block, 'physical id')
    const core = field(block, 'core id')
    if (pkg !== null && core !== null) cores.add(`${pkg}:${core}`)
  }
  const physical = topology.physical ?? (cores.size ? cores.size : Math.max(1, Math.ceil(logical / 2)))
  const avx2 = flags.has('avx2')
  const fma = flags.has('fma')
  const capable = avx2 && fma
  return {
    model: field(first, 'model name') ?? 'Unknown CPU',
    logical,
    physical,
    flags: {
      avx2,
      fma,
      avx512: flags.has('avx512f') && flags.has('avx512bw') && flags.has('avx512vl'),
      vnni: flags.has('avx512_vnni'),
      bf16: flags.has('avx512_bf16'),
    },
    capable,
    reason: capable ? null : NOT_CAPABLE,
  }
}

let cached: Promise<CpuInventory | null> | null = null
let known: CpuInventory | null = null

/** /proc/cpuinfo's text. */
async function cpuinfoText(): Promise<string> {
  return await readFile('/proc/cpuinfo', 'utf8')
}

/** The host CPU, read once per process; null when it cannot be read (never throws). */
export function readCpuInventory(): Promise<CpuInventory | null> {
  cached ??= cpuinfoText().then((text) => (known = parseCpuInventory(text)), () => null)
  return cached
}

/** The CPU as read so far, for synchronous checks: null before the first read lands or when it cannot be read. */
export function cpuInventoryNow(): CpuInventory | null {
  void readCpuInventory()
  return known
}
