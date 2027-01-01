import { LoraChip } from '~/components/models/lora-chip'
import { loraColor } from './colors'

/** A LoRA of a rack, in its rack color (the dot is the one the rack, shelf and graphs draw it with). */
export function RackChip({ sha, name, strength }: { sha: string; name: string; strength?: number }) {
  return <LoraChip name={name} strength={strength} dot={loraColor(sha)} />
}
