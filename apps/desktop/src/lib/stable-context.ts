import { createContext, type Context } from 'react'

/**
 * A React context that keeps its identity through a hot update in development. Vite re-runs a module on an update path
 * that is not a Fast Refresh boundary (a context module that also exports hooks or constants), and a fresh
 * `createContext` there would leave providers that are still mounted on the old object while consumers from the new
 * module read the new one ("must be used inside its provider"). Here the same key returns the same context for the
 * life of the page; without hot updates (a production build, tests) it is a plain `createContext`.
 */
const hot = Boolean((import.meta as { hot?: unknown }).hot)
const contexts = ((globalThis as { __aistudioContexts?: Map<string, Context<unknown>> }).__aistudioContexts ??= new Map())

export function stableContext<T>(key: string, value: T): Context<T> {
  if (!hot) return createContext(value)
  let context = contexts.get(key) as Context<T> | undefined
  if (!context) {
    context = createContext(value)
    contexts.set(key, context as Context<unknown>)
  }
  return context
}
