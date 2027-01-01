/** Checks on the PNGs ComfyUI returns and the app stores. */
const PNG_SIGNATURE = [137, 80, 78, 71, 13, 10, 26, 10]
const PNG_END = [0, 0, 0, 0, 73, 69, 78, 68, 174, 66, 96, 130]

/** A complete PNG: signature at the start and the IEND chunk at the end. */
export function isCompletePng(bytes: Uint8Array): boolean {
  if (bytes.byteLength < 45) return false
  return PNG_SIGNATURE.every((value, index) => bytes[index] === value) &&
    PNG_END.every((value, index) => bytes[bytes.byteLength - PNG_END.length + index] === value)
}

/** Width and height from a PNG's IHDR chunk. */
export function pngSize(bytes: Uint8Array): { width: number; height: number } {
  const view = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength)
  return { width: view.getUint32(16), height: view.getUint32(20) }
}
