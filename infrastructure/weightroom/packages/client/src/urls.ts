/**
 * Builders for the server's plain-URL (non-JSON) routes: `GET /api/media/:recordId/:file`,
 * `GET /api/thumb?url=`. With no `baseUrl` these are root-relative-free (`'api/media/…'`,
 * never a leading `/`), so an `<img src>` built from them resolves against the page's own
 * location — correct when the app is served behind a stripped path prefix.
 */
export function createUrlHelpers(baseUrl: string) {
  const join = (path: string) => (baseUrl ? `${baseUrl}/${path}` : path)
  return {
    /** `path` is `"<recordId>/<file>"`, as `ModelView.media[].url` already gives it relative to the server origin. */
    mediaUrl(path: string): string {
      const clean = path.replace(/^\/+/, '')
      return join(`api/media/${clean}`)
    },
    /** A cached, re-encoded thumbnail for a remote (allowlisted) image URL — never hot-link the source directly. */
    thumbUrl(remoteUrl: string): string {
      return join(`api/thumb?url=${encodeURIComponent(remoteUrl)}`)
    },
  }
}
