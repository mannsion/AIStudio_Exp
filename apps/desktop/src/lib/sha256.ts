import { sha256 } from '@noble/hashes/sha2.js'
import { bytesToHex } from '@noble/hashes/utils.js'

const CHUNK = 4 << 20

/**
 * The SHA-256 of some bytes as 64 lowercase hex characters. WebCrypto's `crypto.subtle` exists only in a secure context
 * (HTTPS or localhost), and AIStudio opened from another computer over the LAN (http://<LAN address>:3000) is not one, so
 * without it the digest is computed in JavaScript, a chunk at a time with a yield between chunks so a large file never
 * freezes the page. Both give the same digest. Browser code hashes only through this.
 */
export async function sha256Hex(data: ArrayBuffer | Uint8Array<ArrayBuffer>, subtle: SubtleCrypto | null = globalThis.crypto?.subtle ?? null): Promise<string> {
  const bytes = data instanceof Uint8Array ? data : new Uint8Array(data)
  if (subtle) return bytesToHex(new Uint8Array(await subtle.digest('SHA-256', bytes)))
  const hash = sha256.create()
  for (let at = 0; at < bytes.length; at += CHUNK) {
    if (at) await new Promise((resolve) => setTimeout(resolve, 0))
    hash.update(bytes.subarray(at, at + CHUNK))
  }
  return bytesToHex(hash.digest())
}
