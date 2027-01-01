/**
 * Putting a request into Bit's composer from the page ("Ask Bit to write the script"). The page announces the words on the window
 * under this event (`detail` is the text) and opens the dock; the dock fills its composer with them. A dock that was closed mounts
 * only after the event, so the words also wait here a few seconds for the dock that opens to take them (`takePendingDraft`).
 */
export const SCRIPTS_DRAFT_EVENT = 'scripts:agent-draft'

/** How long a request waits for a dock that is still opening. */
const PENDING_MS = 5000

let pending: { text: string; at: number } | null = null

export const prefillScriptsAgent = (text: string) => {
  pending = { text, at: Date.now() }
  window.dispatchEvent(new CustomEvent(SCRIPTS_DRAFT_EVENT, { detail: text }))
}

/** The request a page put up in the last few seconds that no dock has taken yet, once: the dock that takes it clears it. */
export function takePendingDraft(): string | null {
  const draft = pending
  pending = null
  return draft && Date.now() - draft.at < PENDING_MS ? draft.text : null
}
