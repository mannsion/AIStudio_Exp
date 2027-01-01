/**
 * One value per server process, shared by every copy of a module (development
 * hot reloads, separate import graphs). Module state such as running-job
 * registries and request contexts must be the same object everywhere: a fresh
 * copy would lose track of work still running in the old module, or read an
 * empty request context. Keep only state here, never code, so edited modules
 * still take effect.
 */
export function processSingleton<T>(key: string, create: () => T): T {
  const store = globalThis as unknown as Record<symbol, T | undefined>
  const symbol = Symbol.for(`aistudio.${key}`)
  return store[symbol] ??= create()
}
