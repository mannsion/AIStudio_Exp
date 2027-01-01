import * as v from 'valibot'
import { isDeepStrictEqual } from 'node:util'
import { desktopBootstrap } from '../../lib/policies/bootstrap'
import type { Files } from './file-store'

/** Validate changed values while preserving values already accepted in this stored document. */
export function validateAssetChange<T extends v.GenericSchema>(schema: T, value: v.InferInput<T>, previous?: unknown): void {
  const result = v.safeParse(schema, value)
  if (result.success) return
  const at = (input: unknown, path: NonNullable<v.BaseIssue<unknown>['path']>) => path.reduce<unknown>((current, item) => current !== null && typeof current === 'object' ? Reflect.get(current, item.key as PropertyKey) : undefined, input)
  const issues = result.issues.filter((issue) => !issue.path?.length || previous === undefined || !isDeepStrictEqual(at(value, issue.path), at(previous, issue.path)))
  if (issues.length) throw new v.ValiError([issues[0], ...issues.slice(1)])
}

/** Existing oversized documents remain editable without permitting further growth beyond their accepted size. */
export function createAssetDocuments(files: () => Files) {
  const sizes = new Map<string, number>()
  async function read(path: string): Promise<unknown | null> {
    const bytes = await files().readBytes(path, desktopBootstrap.storage.documentReadBytes)
    if (!bytes) return null
    sizes.set(path, bytes.byteLength)
    return JSON.parse(new TextDecoder().decode(bytes))
  }
  return {
    read,
    async write(path: string, value: unknown, maximum: number): Promise<void> {
      // The stored size only matters for a document larger than today's limit; a value within it is written directly.
      const size = new TextEncoder().encode(`${JSON.stringify(value, null, 2)}\n`).byteLength
      if (size > maximum && !sizes.has(path)) await read(path)
      const limit = Math.min(desktopBootstrap.storage.documentReadBytes, Math.max(maximum, sizes.get(path) ?? 0))
      await files().writeJson(path, value, limit)
    },
  }
}
