import { useQuery } from '@tanstack/react-query'
import { scratchListQuery } from '../api'

/** A scratch session's tab label: its name (Scratch while the list loads). */
export function ScratchName({ sessionId }: { sessionId: string }) {
  const list = useQuery(scratchListQuery())
  return <>{list.data?.find((item) => item.id === sessionId)?.name ?? 'Scratch'}</>
}
