import { createServerFn } from '@tanstack/react-start'

/**
 * A picture dragged in from a web page or another browser: such a drag often carries no file, only the picture's address
 * (`text/uri-list`, or the `<img>` in `text/html`). `isWebDrag` tells one apart from the app's own drags and from files;
 * `webDropFiles` turns it into a file: a `data:` or `blob:` address is read here, anything else by the browser when the site
 * allows it, else by the app's server (most sites refuse a page on another origin).
 */

/** The most bytes a picture fetched from the web may have. */
const WEB_PICTURE_MAX = 64 * 1024 * 1024
const APP_TYPES = ['application/x-aistudio']

export function isWebDrag(transfer: DataTransfer | null): boolean {
  if (!transfer) return false
  const types = Array.from(transfer.types)
  if (types.includes('Files') || types.some((type) => APP_TYPES.some((own) => type.startsWith(own)))) return false
  return types.includes('text/uri-list') || types.includes('text/html')
}

/** The picture's address in a web drag: the dragged `<img>`'s, else the first link. */
export function webPictureUrl(transfer: DataTransfer): string | null {
  const html = transfer.getData('text/html')
  const img = html ? /<img[^>]+src=["']([^"']+)["']/i.exec(html)?.[1] : undefined
  if (img) return img.replaceAll('&amp;', '&')
  const list = transfer.getData('text/uri-list').split(/\r?\n/).map((line) => line.trim()).find((line) => line && !line.startsWith('#'))
  return list || null
}

const nameOf = (url: string, type: string) => {
  const last = url.startsWith('data:') ? '' : decodeURIComponent(new URL(url).pathname.split('/').pop() ?? '')
  return last && /\.[a-z0-9]{2,5}$/i.test(last) ? last : `picture.${type.split('/')[1]?.replace('jpeg', 'jpg') || 'png'}`
}

/** The server's side: fetches an http(s) picture and answers its bytes (base64) and type. */
export const fetchWebPicture = createServerFn({ method: 'POST' })
  .validator((value: { url: string }) => {
    if (!value || typeof value.url !== 'string' || !/^https?:\/\//i.test(value.url) || value.url.length > 8192) throw new Error('Only a picture on the web (http or https) can be fetched.')
    return { url: value.url }
  })
  .handler(async ({ data }): Promise<{ type: string; base64: string }> => {
    const response = await fetch(data.url, { redirect: 'follow', headers: { accept: 'image/*' } })
    if (!response.ok) throw new Error(`The site answered ${response.status} for the picture.`)
    const type = response.headers.get('content-type')?.split(';')[0]?.trim() ?? ''
    if (!type.startsWith('image/')) throw new Error('What was dropped is not a picture.')
    const bytes = new Uint8Array(await response.arrayBuffer())
    if (bytes.byteLength > WEB_PICTURE_MAX) throw new Error('The picture is too large.')
    let binary = ''
    for (let at = 0; at < bytes.length; at += 0x8000) binary += String.fromCharCode(...bytes.subarray(at, at + 0x8000))
    return { type, base64: btoa(binary) }
  })

/** The dropped web picture as a file, or none when the drag holds no address. */
export async function webDropFiles(transfer: DataTransfer): Promise<File[]> {
  const url = webPictureUrl(transfer)
  if (!url) return []
  if (url.startsWith('data:') || url.startsWith('blob:')) {
    const blob = await (await fetch(url)).blob()
    return [new File([blob], nameOf(url, blob.type), { type: blob.type })]
  }
  try {
    const response = await fetch(url, { mode: 'cors' })
    const blob = response.ok ? await response.blob() : null
    if (blob && blob.type.startsWith('image/')) return [new File([blob], nameOf(url, blob.type), { type: blob.type })]
  } catch { /* the site refuses another origin: the server fetches it */ }
  const fetched = await fetchWebPicture({ data: { url } })
  const bytes = Uint8Array.from(atob(fetched.base64), (char) => char.charCodeAt(0))
  return [new File([bytes], nameOf(url, fetched.type), { type: fetched.type })]
}
