/** Host-path helpers for the disk-use page: forward slashes, no trailing slash, pure string work. */

export const norm = (path: string) => {
  const text = path.replaceAll('\\', '/').replace(/\/{2,}/g, '/')
  return text.length > 1 ? text.replace(/\/+$/, '') : text
}
export const joinPath = (...parts: string[]) => norm(parts.join('/'))
export const dirname = (path: string) => {
  const text = norm(path)
  const cut = text.lastIndexOf('/')
  return cut <= 0 ? '/' : text.slice(0, cut)
}
export const basename = (path: string) => norm(path).split('/').filter(Boolean).at(-1) ?? ''

/** Whether `inner` is `outer` or lies inside it. */
export function isInside(inner: string, outer: string): boolean {
  const a = norm(inner)
  const b = norm(outer)
  return a === b || a.startsWith(b === '/' ? '/' : `${b}/`)
}
