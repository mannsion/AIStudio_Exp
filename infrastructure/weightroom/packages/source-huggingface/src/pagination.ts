/** Extracts the `rel="next"` URL from an HTTP `Link` header, as both HF search and tree endpoints use. */
export function parseNextLink(linkHeader: string | null): string | null {
  if (!linkHeader) return null
  for (const part of linkHeader.split(',')) {
    const match = part.match(/<([^>]+)>\s*;\s*rel="?next"?/i)
    if (match) return match[1]
  }
  return null
}
