/**
 * AIStudio reached over plain HTTP from another computer (http://<LAN address>:3000, AISTUDIO_LAN_ADDRESS) is not a secure
 * context, so the browser leaves out `crypto.randomUUID` and `navigator.clipboard`. This script runs in the page's head
 * before any app code and puts in stand-ins built from what such a page keeps (`crypto.getRandomValues`, `execCommand`).
 * On localhost or HTTPS it changes nothing. `crypto.subtle` has no stand-in: browser code hashes with `sha256Hex` (src/lib/sha256.ts).
 */
export const insecureContextBoot = `(() => {
  if (window.isSecureContext) return
  if (window.crypto && !window.crypto.randomUUID) {
    window.crypto.randomUUID = () => {
      const bytes = window.crypto.getRandomValues(new Uint8Array(16))
      bytes[6] = (bytes[6] & 15) | 64
      bytes[8] = (bytes[8] & 63) | 128
      const hex = Array.from(bytes, (byte) => byte.toString(16).padStart(2, '0')).join('')
      return hex.slice(0, 8) + '-' + hex.slice(8, 12) + '-' + hex.slice(12, 16) + '-' + hex.slice(16, 20) + '-' + hex.slice(20)
    }
  }
  if (!navigator.clipboard) {
    const writeText = (text) => new Promise((resolve, reject) => {
      const area = document.createElement('textarea')
      area.value = text
      area.setAttribute('readonly', '')
      area.style.position = 'fixed'
      area.style.opacity = '0'
      document.body.appendChild(area)
      area.select()
      try { document.execCommand('copy') ? resolve() : reject(new Error('The browser would not copy.')) } catch (error) { reject(error) } finally { area.remove() }
    })
    Object.defineProperty(navigator, 'clipboard', { value: { writeText }, configurable: true })
  }
})()`
