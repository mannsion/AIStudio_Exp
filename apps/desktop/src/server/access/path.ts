/** Match the API router's decoded separators and normalized path segments before applying access policy. */
export function normalizeAccessPath(pathname: string): string | null {
  let decoded: string
  try { decoded = decodeURIComponent(pathname).replaceAll('\\', '/') } catch { return null }
  const segments: string[] = []
  for (const segment of decoded.split('/')) {
    if (!segment || segment === '.') continue
    if (segment === '..') segments.pop()
    else segments.push(segment)
  }
  return `/${segments.join('/')}`.toLowerCase()
}
