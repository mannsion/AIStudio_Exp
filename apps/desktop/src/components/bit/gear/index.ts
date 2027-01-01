import type { ComponentType } from 'react'
import type { HatId } from '../hats'
import { Backpack } from './backpack'
import { BentWrench } from './bent-wrench'
import { Binoculars } from './binoculars'
import { Brush } from './brush'
import { Camera } from './camera'
import { Clapperboard } from './clapperboard'
import { Clipboard } from './clipboard'
import { Dice } from './dice'
import { FilmReel } from './film-reel'
import { Flask } from './flask'
import { Gavel } from './gavel'
import { GlassesBadge, GlassesWorn } from './glasses'
import { Goggles, GogglesWorn } from './goggles'
import { Hammer, Anvil } from './hammer'
import { Magnifier } from './magnifier'
import { Megaphone } from './megaphone'
import { Popcorn } from './popcorn'
import { Rifle } from './rifle'
import { Scissors } from './scissors'
import { Wrench } from './wrench'

export type GearId = 'binoculars' | 'backpack' | 'wrench' | 'brush' | 'camera' | 'dice' | 'magnifier' | 'goggles' | 'flask' | 'rifle' | 'hammer' | 'clipboard' | 'bent-wrench' | 'glasses'
  | 'clapperboard' | 'megaphone' | 'gavel' | 'film-reel' | 'popcorn' | 'scissors'

/** One prop: what Bit holds at its hand anchor (local origin, drawn upward), what it wears on the eyes or stands by, and the hat
 * that comes with it (worn while it is in hand, over the view's own). */
export type GearSpec = { label: string; Hand: ComponentType; Worn?: ComponentType; Ground?: ComponentType; /** drawn instead of `Hand` in the reduced-motion badge */ Badge?: ComponentType; hat?: HatId }

export const GEAR: Record<GearId, GearSpec> = {
  binoculars: { label: 'Binoculars', Hand: Binoculars },
  backpack: { label: 'Backpack', Hand: Backpack },
  wrench: { label: 'Wrench', Hand: Wrench },
  brush: { label: 'Paint brush', Hand: Brush },
  camera: { label: 'Camera', Hand: Camera },
  dice: { label: 'Dice', Hand: Dice },
  magnifier: { label: 'Magnifier and marker', Hand: Magnifier },
  goggles: { label: 'Scan goggles', Hand: Goggles, Worn: GogglesWorn },
  flask: { label: 'Flask', Hand: Flask },
  rifle: { label: 'Hunting rifle', Hand: Rifle, hat: 'camo-hat' },
  hammer: { label: 'Hammer and anvil', Hand: Hammer, Ground: Anvil },
  clipboard: { label: 'Clipboard', Hand: Clipboard },
  'bent-wrench': { label: 'Bent wrench', Hand: BentWrench },
  // Worn, never held: nothing in the hand.
  glasses: { label: 'Reading glasses', Hand: () => null, Worn: GlassesWorn, Badge: GlassesBadge },
  clapperboard: { label: 'Clapperboard', Hand: Clapperboard },
  megaphone: { label: 'Megaphone', Hand: Megaphone },
  gavel: { label: 'Gavel', Hand: Gavel },
  'film-reel': { label: 'Film reel', Hand: FilmReel },
  popcorn: { label: 'Popcorn', Hand: Popcorn },
  scissors: { label: 'Scissors', Hand: Scissors },
}
