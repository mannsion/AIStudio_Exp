import { usePluginHostSelector } from '~/lib/plugins/host/context'
import { videoPlace } from '../../../contracts/paths'

/** The agent profile that works a Scripts session (agent docs profiles/video-scripts). */
export { SCRIPTS_AGENT as SCRIPTS_PROFILE } from '../../contracts/targets'

/**
 * The open session's id from the route (`/video/scripts/<id>`), or an empty string elsewhere. The dock sits beside the page, not
 * under its provider, so it finds the session the way the Video module decides to show it: by the path.
 */
export function useCurrentScriptsId(): string {
  const pathname = usePluginHostSelector((state) => state.location.pathname)
  const place = videoPlace(pathname)
  return place.part === 'scripts' ? place.id : ''
}
