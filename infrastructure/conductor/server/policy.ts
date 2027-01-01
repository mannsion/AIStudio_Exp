import { readFileSync } from 'node:fs'

export type ConductorBootstrapPolicy = {
  version: 1
  http: { jsonRequestBytes: number; modelRequestBytes: number }
}

export function parseBootstrapPolicy(value: unknown): ConductorBootstrapPolicy {
  if (!value || typeof value !== 'object' || Array.isArray(value)) throw new Error('Invalid Conductor bootstrap policy.')
  const input = value as Record<string, unknown>
  if (input.version !== 1 || Object.keys(input).sort().join() !== 'http,version') throw new Error('Invalid Conductor bootstrap policy fields.')
  const http = input.http as Record<string, unknown> | undefined
  if (!http || Object.keys(http).sort().join() !== 'jsonRequestBytes,modelRequestBytes') throw new Error('Invalid Conductor HTTP policy.')
  for (const value of Object.values(http)) if (typeof value !== 'number' || !Number.isSafeInteger(value) || value <= 0) throw new Error('Conductor HTTP bounds must be positive integers.')
  return input as ConductorBootstrapPolicy
}

export const conductorBootstrapPolicy = parseBootstrapPolicy(JSON.parse(readFileSync(
  process.env.CONDUCTOR_POLICY ?? new URL('../../configuration/services/conductor/policy.json', import.meta.url),
  'utf8',
)))
