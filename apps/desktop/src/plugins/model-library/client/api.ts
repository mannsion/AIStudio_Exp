import { queryOptions } from '@tanstack/react-query'
import { createServerFn } from '@tanstack/react-start'

/** Server functions and queries for the Models section (weightroom, src/server/weightroom/). */
export type WeightroomSignIn = { ok: true; url: string } | { ok: false; error: string }

export const getWeightroomSignIn = createServerFn({ method: 'GET' }).handler(async (): Promise<WeightroomSignIn> => {
  const { weightroomSignIn } = await import('~/plugins/model-library/server/sign-in')
  return weightroomSignIn()
})

/**
 * Weightroom's sign-in link: single use, so each mounted frame (`frame` names it) gets its own and a remounted frame
 * never reloads a code its predecessor already redeemed. Never refetched behind the frame's back.
 */
export const weightroomSignInQuery = (frame: string) => queryOptions({
  queryKey: ['weightroom', 'sign-in', frame],
  queryFn: async () => {
    const signIn = await getWeightroomSignIn()
    if (!signIn.ok) throw new Error(signIn.error)
    return signIn.url
  },
  staleTime: Infinity,
  gcTime: 0,
  retry: false,
  refetchOnWindowFocus: false,
})
