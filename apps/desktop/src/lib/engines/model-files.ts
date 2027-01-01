/**
 * The model files a ComfyUI graph loads, by the names its loaders take (`flux1-dev.safetensors`, `loras/x.safetensors`): every
 * string input that ends in a model file extension, wherever it sits (a loader's own input, an entry of a LoRA list, a nested
 * object). Weightroom is told these names so its Storage page knows which models were really run (`POST api/usage`).
 */
const MODEL_FILE = /\.(safetensors|gguf|ckpt|pt|pth|bin|sft|onnx)$/i

/** Weightroom's bounds for one report (`POST api/usage`). */
export const MAX_REPORTED_NAMES = 200
export const MAX_REPORTED_NAME_LENGTH = 300

export function modelFilesOf(value: unknown): string[] {
  const found = new Set<string>()
  const seen = new Set<object>()
  const visit = (item: unknown) => {
    if (typeof item === 'string') {
      const name = item.trim()
      if (name.length > 0 && name.length <= MAX_REPORTED_NAME_LENGTH && MODEL_FILE.test(name)) found.add(name)
    } else if (item && typeof item === 'object' && !seen.has(item)) {
      seen.add(item)
      for (const child of Array.isArray(item) ? item : Object.values(item)) visit(child)
    }
  }
  visit(value)
  return [...found].sort().slice(0, MAX_REPORTED_NAMES)
}
