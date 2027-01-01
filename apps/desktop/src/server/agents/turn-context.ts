import { AsyncLocalStorage } from 'node:async_hooks'
import { processSingleton } from '../process-singleton'

/** The agent turn a tool call runs for; work it starts (image runs) becomes a child job of that turn in Conductor. */
const turn = processSingleton('agents.turn-context', () => new AsyncLocalStorage<string>())

export function runInTurn<T>(turnId: string, fn: () => Promise<T>): Promise<T> {
  return turn.run(turnId, fn)
}

export function currentAgentTurn(): string | null {
  return turn.getStore() ?? null
}
