import { BLUR_NSFW_KEY, type ContentPolicy, POLICY_MESSAGE, READY_MESSAGE, usePersistentState } from '@weightroom/ui'
import { useEffect, useMemo, useState } from 'react'

/** Whether a host app (AIStudio) frames this page: it then decides the content policy. */
export const framed = typeof window !== 'undefined' && window.self !== window.top

/**
 * The content policy: weightroom's own "Show NSFW controls" setting when standalone; when framed,
 * what the host says (asked for with a ready message on load, updated whenever the host's
 * setting changes), off until it answers. Only same-origin hosts are listened to. NSFW images blur
 * while NSFW is not allowed; with it allowed, weightroom's own "Blur NSFW images" setting decides.
 */
export function useContentPolicySource(): { policy: ContentPolicy; blurSetting: boolean; setBlurNsfw: (blur: boolean) => void; setAllowNsfw?: (allow: boolean) => void } {
  const [standalone, setStandalone] = usePersistentState('settings.allowNsfw', false)
  const [blur, setBlurNsfw] = usePersistentState(BLUR_NSFW_KEY, true)
  const [hosted, setHosted] = useState(false)
  useEffect(() => {
    if (!framed) return
    const onMessage = (event: MessageEvent) => {
      if (event.origin !== location.origin || event.data?.type !== POLICY_MESSAGE) return
      setHosted(Boolean(event.data.allowNsfw))
    }
    addEventListener('message', onMessage)
    parent.postMessage({ type: READY_MESSAGE }, location.origin)
    return () => removeEventListener('message', onMessage)
  }, [])
  const allowNsfw = framed ? hosted : standalone
  const policy = useMemo(() => ({ allowNsfw, blurNsfw: !allowNsfw || blur }), [allowNsfw, blur])
  return framed ? { policy, blurSetting: blur, setBlurNsfw } : { policy, blurSetting: blur, setBlurNsfw, setAllowNsfw: setStandalone }
}
