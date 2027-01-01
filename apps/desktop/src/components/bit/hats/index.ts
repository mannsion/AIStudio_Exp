import type { ComponentType } from 'react'
import { Beret } from './beret'
import { CamoHat } from './camo-hat'
import { Crown } from './crown'
import { HardHat } from './hard-hat'
import { Headphones } from './headphones'
import { JudgeWig } from './judge-wig'
import { MiningHelmet } from './mining-helmet'
import { PartyHat } from './party-hat'

export type HatId = 'mining-helmet' | 'beret' | 'judge-wig' | 'headphones' | 'hard-hat' | 'party-hat' | 'camo-hat' | 'crown'

/** One hat, worn on the head: drawn in the avatar's head coordinates above the head rect (x 28–68, y 12–42). `label` is how
 * Bit's accessible name says it ("wearing …"); the antenna (x 48, y 1.5–12) is `hidden` under the hat or pokes `through` it;
 * a `lamp` shines its beam while Bit works or scans. */
export type HatSpec = { label: string; Art: ComponentType; antenna: 'hidden' | 'through'; lamp?: boolean }

export const HATS: Record<HatId, HatSpec> = {
  'mining-helmet': { label: 'a mining helmet with a headlamp', Art: MiningHelmet, antenna: 'hidden', lamp: true },
  beret: { label: "a director's beret", Art: Beret, antenna: 'hidden' },
  'judge-wig': { label: "a judge's wig", Art: JudgeWig, antenna: 'through' },
  headphones: { label: 'headphones', Art: Headphones, antenna: 'through' },
  'hard-hat': { label: 'a hard hat', Art: HardHat, antenna: 'hidden' },
  'party-hat': { label: 'a party hat', Art: PartyHat, antenna: 'hidden' },
  'camo-hat': { label: 'a camo hat', Art: CamoHat, antenna: 'hidden' },
  crown: { label: 'a crown', Art: Crown, antenna: 'through' },
}
