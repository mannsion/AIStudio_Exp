import { useQuery } from '@tanstack/react-query'
import { scriptsListQuery } from '../queries'

/** A Scripts session's name for its tab label (undefined while the list loads). */
export function useScriptsName(sessionId: string): string | undefined {
  return useQuery(scriptsListQuery()).data?.find((item) => item.id === sessionId)?.name
}
