import { createContext, useContext } from 'react'
import type { WeightroomClient } from '../../client/mod.ts'

export const WeightroomContext = createContext<WeightroomClient | null>(null)

/** The client given to the nearest `WeightroomProvider`. Throws outside one — every hook needs it. */
export function useWeightroom(): WeightroomClient {
  const client = useContext(WeightroomContext)
  if (!client) throw new Error('useWeightroom() must be used inside a <WeightroomProvider>')
  return client
}
