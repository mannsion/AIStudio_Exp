/**
 * Agent focus: what the user is looking at, published by a page for its agent subject. The
 * server keeps the newest per subject in memory (src/server/agents/focus.ts); a profile renders it at the top of its State, so a
 * switch mid-turn reaches the agent at its next step, and the profile may offer tools by it (`sessionOverrides`).
 */
export type AgentFocus = {
  /** the page's area ("compose", "shots"…) */
  area: string
  /** what is selected, most important first */
  selection: { kind: string; id: string; label: string }[]
  /** one line the agent reads as it is ("Shot 'Bedtime 3' (References): first pin {{girl on bed}}; the user is at frame 120 of the audio lane") */
  detail: string
  at: number
}

/** The focus as the agent's State says it: "You are in Compose. Selected: board 'June on bed', version 3. <detail>". */
export function focusLine(focus: AgentFocus | null, areaLabel: (area: string) => string = (area) => area): string {
  if (!focus) return 'Nothing is selected on the page.'
  const selected = focus.selection.map((item) => `${item.kind} ${item.label}`).join(', ')
  return [`You are in ${areaLabel(focus.area)}.`, selected ? `Selected: ${selected}.` : '', focus.detail.trim()].filter(Boolean).join(' ')
}
