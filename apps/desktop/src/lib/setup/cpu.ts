import type { CpuInventory } from '../../../../../infrastructure/conductor/contracts/setup-status'

/** One line for the Available compute devices card: "AMD Ryzen 9 9950X3D · 16 cores · 32 threads · AVX-512 · VNNI". */
export function describeCpu(cpu: CpuInventory): string {
  const { flags } = cpu
  return [
    cpu.model, `${cpu.physical} cores`, `${cpu.logical} threads`,
    flags.avx512 ? 'AVX-512' : flags.avx2 ? 'AVX2' : null, flags.vnni ? 'VNNI' : null,
  ].filter(Boolean).join(' · ')
}

/** Why a CPU cannot run a CPU-capable service, in a sentence, or null when it can (or has not been read yet). */
export function cpuProblem(cpu: CpuInventory | null): string | null {
  return cpu && !cpu.capable ? cpu.reason?.trim() || 'It lacks the instructions the service needs (AVX2 and FMA).' : null
}
