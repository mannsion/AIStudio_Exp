import type { JudgeRecord, PictureLineage, PictureMetadata, PictureOrigin } from '~/lib/pictures/types'

/** What the JSON view shows: the plugin's own record (when it gives one) with the picture's metadata as its `picture` block. */
export function metadataJson(metadata: PictureMetadata | null, extra?: Record<string, unknown>): unknown {
  if (!metadata) return extra ?? null
  return extra ? { ...extra, picture: metadata } : metadata
}

/** The words for how a picture came to be. */
export function originText(origin: PictureOrigin): string {
  switch (origin.by) {
    case 'generated': return 'Generated from a prompt'
    case 'edited': return 'Edited by a model run'
    case 'derived': return 'Derived (resized, cropped or split)'
    case 'frame': return 'Frame cut from a video'
    case 'imported': return 'Imported from a file'
  }
}

/** The words for one lineage step. */
export function lineageText(step: PictureLineage): string {
  const how: Record<PictureLineage['how'], string> = {
    copied: 'Copied from', edited: 'Edited from', derived: 'Derived from', reference: 'Used as a reference by', frame: 'Frame of', imported: 'Imported as',
  }
  return `${how[step.how]} ${step.label}`
}

/** One line on the judge's state, or null when it has a result to show in full. */
export function judgeStateText(judge: JudgeRecord | undefined): string | null {
  if (!judge) return 'Not judged yet.'
  switch (judge.state) {
    case 'pending': return 'Looking at the picture…'
    case 'failed': return `Could not judge the picture: ${judge.error}`
    case 'unavailable': return `No judge: ${judge.reason}`
    case 'ready': return null
  }
}

/** True while the keyboard is in a field (the viewer's keys then stay out of the way). */
export function typingTarget(target: EventTarget | null): boolean {
  const element = target as HTMLElement | null
  return Boolean(element && (element.isContentEditable || /^(INPUT|TEXTAREA|SELECT)$/.test(element.tagName)))
}
