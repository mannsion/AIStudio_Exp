import { test } from 'bun:test'
import { parseCpuInventory } from '../server/control/compute/cpu.ts'
import { GpuConfigurationError, validateAllocation } from '../contracts/gpu.ts'
import { assert, assertEquals, rejects } from './test-helpers.ts'

const entry = (id: number, core: number, flags: string, model = 'Test CPU') =>
  `processor\t: ${id}\nmodel name\t: ${model}\nphysical id\t: 0\ncore id\t\t: ${core}\nflags\t\t: ${flags}\n`

const AVX2 = 'fpu sse4_2 avx avx2 fma bmi2'
const ZEN5 = `${AVX2} avx512f avx512bw avx512vl avx512_vnni avx512_bf16`

test('a Zen 5 style cpuinfo reports AVX-512, VNNI and BF16 with SMT pairs counted as one core', () => {
  const text = [0, 1, 2, 3].map((core) => entry(core, core, ZEN5, 'AMD Ryzen 9 9950X3D')).concat([0, 1, 2, 3].map((core) => entry(core + 4, core, ZEN5, 'AMD Ryzen 9 9950X3D'))).join('\n')
  const cpu = parseCpuInventory(text)
  assertEquals(cpu.model, 'AMD Ryzen 9 9950X3D')
  assertEquals(cpu.logical, 8)
  assertEquals(cpu.physical, 4)
  assertEquals(cpu.flags, { avx2: true, fma: true, avx512: true, vnni: true, bf16: true })
  assert(cpu.capable && cpu.reason === null)
})

test('an AVX2-only CPU is capable without AVX-512', () => {
  const cpu = parseCpuInventory([0, 1].map((id) => entry(id, id, AVX2)).join('\n'))
  assertEquals(cpu.flags, { avx2: true, fma: true, avx512: false, vnni: false, bf16: false })
  assert(cpu.capable)
})

test('a CPU without AVX2 is not capable and says why; physical cores fall back to half the logical ones', () => {
  const text = [0, 1, 2, 3].map((id) => `processor\t: ${id}\nmodel name\t: Old CPU\nflags\t\t: fpu sse4_2 avx\n`).join('\n')
  const cpu = parseCpuInventory(text)
  assert(!cpu.capable)
  assertEquals(cpu.physical, 2)
  assert(cpu.reason?.includes('AVX2'))
})

const catalog = { services: [{ id: 'vision', label: 'Vision', hardware: { allowed: ['cpu', 'nvidia'] as const, exclusive: false, environment: 'VISION_GPU' } }] }
const connections = { vision: { mode: 'local' as const } }

test('a CPU allocation is refused on an incapable CPU and accepted otherwise', async () => {
  const value = { vision: { kind: 'cpu' } }
  const bad = { capable: false, reason: 'This CPU has no AVX2/FMA: the vision service cannot run on it.' }
  await rejects(() => validateAllocation(catalog, connections, value, undefined, [], bad), 'Vision cannot run on this CPU')
  assertEquals(validateAllocation(catalog, connections, value, undefined, [], { capable: true, reason: null }), { vision: { kind: 'cpu' } })
  assertEquals(validateAllocation(catalog, connections, value), { vision: { kind: 'cpu' } })
  assertEquals(validateAllocation(catalog, connections, value, undefined, [], null), { vision: { kind: 'cpu' } })
  assert(new GpuConfigurationError('x') instanceof Error)
})
