import { useCallback, useSyncExternalStore } from 'react'

/** Whether a CSS media query matches, following its changes (false when rendered on the server). */
export function useMediaQuery(query: string): boolean {
  const subscribe = useCallback((change: () => void) => {
    const list = window.matchMedia(query)
    list.addEventListener('change', change)
    return () => list.removeEventListener('change', change)
  }, [query])
  return useSyncExternalStore(subscribe, () => window.matchMedia(query).matches, () => false)
}
