/**
 * Bit, the app's robot avatar, for any plugin's view. To plug him in: write a `BitAdapter` (the targets' attribute, the staged
 * state and its diff into beats, how each beat is performed, what each tool call carries and says, what its questions are about,
 * the lock's words, Bit's hat there), mark the view's targets with the attribute, stage the state with `useStage`, follow the
 * agent with `useToolEntries`, mount `PresenceLayer` in the view's root and put `BitSwitch` with `BitDock` beside it at the right
 * end of its toolbar: Bit rests in the dock whenever he waits and leaves it only to act. `markUserEdit` lets the user's own edits
 * show at once.
 */
export { lineFor, type Act, type BitAdapter, type Cue, type LockHooks, type Study, type StudyHooks } from './adapter'
export { Bit, type BitState } from './avatar'
export { ASK, num, record, scoreText, short, text, type Choreography, type PresenceActionKind, type PresenceStep, type Rec, type ToolEntry } from './choreography'
export { useAgentRunning, useToolEntries } from './entries'
export type { GearId } from './gear'
export type { LockPhrases, Probe } from './guard'
export type { HatId } from './hats'
export { PresenceLayer, type PresenceLayerProps } from './layer'
export { Stage, type Beat, type StageOrigin } from './stage'
export { BitDock, bitSay, BitSwitch, useBitSettings, type BitSettings } from './switch'
export { markUserEdit, useStage } from './use-stage'
