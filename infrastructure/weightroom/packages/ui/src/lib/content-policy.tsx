import { createContext, useContext } from 'react'

/**
 * What the UI may offer. NSFW controls ("Show NSFW", NSFW search results) appear only when
 * allowed: by weightroom's own setting when it runs standalone, or by the host that frames it
 * (AIStudio decides per workspace). Off by default. `blurNsfw`: whether NSFW images blur until
 * clicked; always while NSFW is not allowed, else weightroom's own setting (Settings › Content).
 */
export type ContentPolicy = { allowNsfw: boolean; blurNsfw: boolean }

const ContentPolicyContext = createContext<ContentPolicy>({ allowNsfw: false, blurNsfw: true })

export const ContentPolicyProvider = ContentPolicyContext.Provider

export function useContentPolicy(): ContentPolicy {
  return useContext(ContentPolicyContext)
}

/** The message a framing host sends to set the policy (and the one weightroom sends to ask for it). */
export const POLICY_MESSAGE = 'weightroom:policy'
export const READY_MESSAGE = 'weightroom:ready'

/** Where the Civitai safe rating (the cap on results while NSFW is off) is remembered; Settings › Content changes it. */
export const SAFE_RATING_KEY = 'settings.civitai.safeRating'
/** The words that hide Civitai models while NSFW is off. */
export const HIDDEN_WORDS_KEY = 'settings.civitai.hiddenWords'
/** Whether NSFW images blur (on unless turned off in Settings › Content, which only NSFW allowed offers). */
export const BLUR_NSFW_KEY = 'settings.blurNsfw'
